import ray
from typing import Dict, List, Optional, Tuple, Any
from collections import defaultdict, deque
import uuid
import asyncio
import time

from .env import Simulator, VLNCEEnv
from .env_config import VLNCEEnvConfig
from .service_config import VLNCEServiceConfig
from .utils.serial_utils import serialize_observation

@ray.remote(num_cpus=0.25)
class ActorPool:
    def __init__(self, logical_to_physical, gpu_plan, resource_prefix):
        self.logical_to_physical = logical_to_physical
        self.gpu_plan = gpu_plan
        self.condition = asyncio.Condition()
        self.resources = {} # id->simulator. Each resource(simulator) has a unique id
        self.in_use = set() # records the id of in-use resources
        self.free_by_key = defaultdict(deque)  # cache_key -> deque of resource ids
        self.resource_prefix = resource_prefix
        
        self.max_in_use = 0
        asyncio.get_event_loop().create_task(self._periodic_print_status())
             

    async def init_pool(self, dataset):
        async with self.condition:
            initial_cache_key = uuid.uuid4() # 统一初始化为一个随机的cache_key
            for logical_gpu_id, count in enumerate(self.gpu_plan):
                physical_gpu_id = self.logical_to_physical[logical_gpu_id]
                for _ in range(count):
                    worker = Simulator.options(lifetime="detached", resources={f"{self.resource_prefix}_gpu{logical_gpu_id}": 1}).remote(physical_gpu_id, dataset)
                    rid = self.resource_prefix + str(uuid.uuid4())
                    self.resources[rid] = worker
                    self.free_by_key[initial_cache_key].append(rid)
                    
            self.condition.notify_all()
                
    async def get_status(self):
        async with self.condition:
            total = len(self.resources)
            in_use = len(self.in_use)
            free = total - in_use
            return {
                "resource_prefix": self.resource_prefix,
                "total": total,
                "in_use": in_use,
                "free": free,
                "max_in_use": self.max_in_use,
                "gpu_plan": list(self.gpu_plan),
            }

    async def acquire_many(self, cache_keys: List[str], timeout_s: Optional[float] = 120.0):
        if len(cache_keys) == 0:
            return []
        async with self.condition:
            request_size = len(cache_keys)
            total = len(self.resources)
            if request_size > total:
                raise RuntimeError(
                    f"[ActorPool:{self.resource_prefix}] request needs {request_size} simulators, "
                    f"but pool capacity is only {total}. Increase vlnce.*_gpu_plan or reduce "
                    "train_batch_size/rollout.n."
                )
            deadline = None if timeout_s is None else time.monotonic() + float(timeout_s)
            while True:
                acquired = [] # list of (rid, original_cache_key)
                # used_ids = set()
                fallback_keys = []

                for key in cache_keys:
                    queue = self.free_by_key[key]
                    if queue:
                        rid = queue.popleft()
                        self.in_use.add(rid)
                        acquired.append((rid, key))
                    else:
                        acquired.append((None, None))
                        fallback_keys.append(key)

                # Try to fulfill fallback keys with any remaining free resources
                if fallback_keys:
                    # Available fallback pool: all non-empty queues from other keys
                    for i, (rid, key) in enumerate(acquired):
                        if rid is not None:
                            continue
                        for alt_key, queue in self.free_by_key.items():
                            if queue:
                                rid = queue.popleft()
                                self.in_use.add(rid)
                                acquired[i] = (rid, alt_key)
                                break

                # Check if fully satisfied
                if all(rid is not None for rid, _ in acquired):
                    return [(rid, self.resources[rid]) for rid, _ in acquired]

                # Rollback all partial acquisitions
                for rid, key in acquired:
                    if rid is not None:
                        self.in_use.remove(rid)
                        self.free_by_key[key].appendleft(rid)

                if deadline is None:
                    await self.condition.wait()
                else:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        status = {
                            "total": len(self.resources),
                            "in_use": len(self.in_use),
                            "free": len(self.resources) - len(self.in_use),
                            "requested": request_size,
                        }
                        raise TimeoutError(
                            f"[ActorPool:{self.resource_prefix}] timed out waiting for simulators: {status}"
                        )
                    try:
                        await asyncio.wait_for(self.condition.wait(), timeout=remaining)
                    except asyncio.TimeoutError as exc:
                        status = {
                            "total": len(self.resources),
                            "in_use": len(self.in_use),
                            "free": len(self.resources) - len(self.in_use),
                            "requested": request_size,
                        }
                        raise TimeoutError(
                            f"[ActorPool:{self.resource_prefix}] timed out waiting for simulators: {status}"
                        ) from exc
            
    async def release_many(self, resource_ids, cache_keys):
        assert len(resource_ids) == len(cache_keys)
        async with self.condition:
            for rid, key in zip(resource_ids, cache_keys):
                if rid in self.in_use:
                    self.in_use.remove(rid)
                    self.free_by_key[key].append(rid)
                else:
                    print(f"[ActorPool:{self.resource_prefix}] ignoring release of non-busy resource {rid}")
            self.condition.notify_all()
        
    def get_resource_prefix(self):
        return self.resource_prefix
    
    async def _periodic_print_status(self, interval: int = 10):
        while True:
            await asyncio.sleep(interval)
            self.print_resource_status()
    
    def print_resource_status(self):
        total = len(self.resources)
        in_use = len(self.in_use)
        free = total - in_use
        self.max_in_use = max(self.max_in_use, in_use)
        print(f"[ActorPool:{self.resource_prefix}] Total: {total}, In use: {in_use}, Free: {free}, Max in use: {self.max_in_use}")
    
@ray.remote(num_cpus=0.1)
class VLNCEActor:
    def __init__(self, cfg: VLNCEEnvConfig, sim, save_video_dir: str):
        self.env_config = cfg
        self.env = VLNCEEnv(cfg, sim, save_video_dir)

    def ping(self) -> bool:
        return True

    def reset(self, seed: Optional[int] = None) -> Tuple[Dict, Dict]:
        obs, info = self.env.reset(seed=seed)
        return serialize_observation(obs), info

    def step(self, action: Any) -> Tuple[Dict, float, bool, Dict]:
        obs, reward, done, info = self.env.step(action)
        return serialize_observation(obs), reward, done, info

    def restore(self, state_id: str) -> Dict:
        return self.env.restore_state(state_id)

    def get_system_prompt(self) -> str:
        return self.env.system_prompt()
    
    def compute_reward(self):
        return self.env.compute_reward()

    def close(self):
        self.env.close()

@ray.remote(num_cpus=0.5)
class VLNCEService:
    def __init__(
        self,
        config: VLNCEServiceConfig,
        r2r_actor_pool,
        rxr_actor_pool,
        r2r_dataset,
        rxr_dataset,
    ):
        self.config = config
        self.actors = {}
        self.sims = {}
        
        self.r2r_actor_pool = r2r_actor_pool
        self.rxr_actor_pool = rxr_actor_pool
        self.r2r_dataset = r2r_dataset
        self.rxr_dataset = rxr_dataset
        
        self.r2r_resource_prefix = ray.get(self.r2r_actor_pool.get_resource_prefix.remote())
        self.rxr_resource_prefix = ray.get(self.rxr_actor_pool.get_resource_prefix.remote())

    def get_capacity(self) -> Dict[str, Dict[str, Any]]:
        r2r_status, rxr_status = ray.get([
            self.r2r_actor_pool.get_status.remote(),
            self.rxr_actor_pool.get_status.remote(),
        ])
        return {
            "r2r": r2r_status,
            "rxr": rxr_status,
            "active_envs": len(self.actors),
        }

    def validate_episode_coverage(self, items: List[Dict[str, Any]]) -> Dict[str, Any]:
        keys_by_source = defaultdict(list)
        for item in items:
            data_source = str(item.get("data_source", "")).strip()
            split = str(item.get("split", "")).strip()
            episode_id = item.get("episode_id")
            if data_source not in {"r2r", "rxr"}:
                raise ValueError(f"unsupported data_source={data_source!r}")
            if not split or episode_id is None:
                raise ValueError(
                    f"coverage item requires split and episode_id: {item!r}"
                )
            keys_by_source[data_source].append((split, episode_id))

        missing = []
        descriptions = {}
        for data_source, dataset in (
            ("r2r", self.r2r_dataset),
            ("rxr", self.rxr_dataset),
        ):
            keys = keys_by_source[data_source]
            if not keys:
                continue
            if dataset is None:
                missing.extend(
                    {
                        "data_source": data_source,
                        "split": split,
                        "episode_id": str(episode_id),
                    }
                    for split, episode_id in keys
                )
                continue
            source_missing, description = ray.get([
                dataset.missing_episode_keys.remote(keys),
                dataset.describe.remote(),
            ])
            descriptions[data_source] = description
            missing.extend(
                {"data_source": data_source, **item}
                for item in source_missing
            )
        return {
            "checked": len(items),
            "missing": missing,
            "datasets": descriptions,
        }

    @staticmethod
    def _ensure_free_capacity(data_source: str, requested: int, status: Dict[str, Any]) -> None:
        if requested <= 0:
            return
        total = int(status.get("total", 0))
        free = int(status.get("free", 0))
        if requested > total:
            raise RuntimeError(
                f"Insufficient {data_source} simulator capacity: requested {requested}, total {total}. "
                "For official R2R H800 screening with train_batch_size=8 and rollout.n=4, "
                "the server needs at least 32 R2R simulator slots."
            )
        if requested > free:
            raise RuntimeError(
                f"Insufficient free {data_source} simulators: requested {requested}, free {free}, total {total}. "
                "This usually means another rollout/warmup is still holding simulators or the server GPU plan is too small."
            )

    def create_environments_batch(self, ids2configs: Dict[str, VLNCEEnvConfig]) -> None:
    
        id_to_cfgs = {id: VLNCEEnvConfig(**cfg['env_config']) for id, cfg in ids2configs.items()}
        id_to_cfgs_by_data_source = defaultdict(dict)
        for id, cfg in id_to_cfgs.items():
            assert cfg.data_source in ['r2r', 'rxr'], f"Unsupported data source: {cfg.data_source}"
            id_to_cfgs_by_data_source[cfg.data_source].update({ id: cfg })

        # If a caller reuses an ID, release the previous environment first.
        existing_ids = [env_id for env_id in id_to_cfgs if env_id in self.sims]
        if existing_ids:
            self.close_batch(existing_ids)

        capacity = self.get_capacity()
        self._ensure_free_capacity(
            "r2r",
            len(id_to_cfgs_by_data_source["r2r"]),
            capacity["r2r"],
        )
        self._ensure_free_capacity(
            "rxr",
            len(id_to_cfgs_by_data_source["rxr"]),
            capacity["rxr"],
        )

        # Validate the full batch before reserving simulators.  A split/episode
        # mismatch must fail clearly and atomically instead of killing a
        # partially-created VLNCEActor with an opaque assertion.
        validation_futures = []
        validation_sources = []
        for data_source, dataset in (
            ("r2r", self.r2r_dataset),
            ("rxr", self.rxr_dataset),
        ):
            cfgs = id_to_cfgs_by_data_source[data_source].values()
            episode_keys = [(cfg.split, cfg.episode_id) for cfg in cfgs]
            if episode_keys:
                if dataset is None:
                    raise RuntimeError(
                        f"No {data_source} dataset is loaded for {episode_keys!r}"
                    )
                validation_sources.append(data_source)
                validation_futures.append(
                    dataset.missing_episode_keys.remote(episode_keys)
                )
        if validation_futures:
            for data_source, missing in zip(
                validation_sources, ray.get(validation_futures)
            ):
                if missing:
                    raise KeyError(
                        f"{data_source} dataset does not cover requested "
                        f"(split, episode_id) keys: {missing[:8]}"
                    )
        
        r2r_cache_keys = [cfg.cache_key for cfg in id_to_cfgs_by_data_source['r2r'].values()]
        rxr_cache_keys = [cfg.cache_key for cfg in id_to_cfgs_by_data_source['rxr'].values()]
        r2r_sims, rxr_sims = ray.get([
            self.r2r_actor_pool.acquire_many.remote(r2r_cache_keys),
            self.rxr_actor_pool.acquire_many.remote(rxr_cache_keys)
        ])
    
        futures = {}
        new_sims = {}
        for (env_id, cfg), cache_key, (rid, sim) in zip(id_to_cfgs_by_data_source['r2r'].items(), r2r_cache_keys, r2r_sims):
            actor = VLNCEActor.remote(cfg, sim, self.config.save_video_dir)
            futures[env_id] = actor
            new_sims[env_id] = (rid, cache_key, sim)
        
        for (env_id, cfg), cache_key, (rid, sim) in zip(id_to_cfgs_by_data_source['rxr'].items(), rxr_cache_keys, rxr_sims):
            actor = VLNCEActor.remote(cfg, sim, self.config.save_video_dir)
            futures[env_id] = actor
            new_sims[env_id] = (rid, cache_key, sim)
        
        try:
            ray.get([actor.ping.remote() for actor in futures.values()])
        except Exception:
            for actor in futures.values():
                try:
                    ray.kill(actor, no_restart=True)
                except Exception:
                    pass

            r2r_resource_ids = []
            r2r_release_cache_keys = []
            rxr_resource_ids = []
            rxr_release_cache_keys = []
            for rid, cache_key, _ in new_sims.values():
                if rid.startswith(self.r2r_resource_prefix):
                    r2r_resource_ids.append(rid)
                    r2r_release_cache_keys.append(cache_key)
                elif rid.startswith(self.rxr_resource_prefix):
                    rxr_resource_ids.append(rid)
                    rxr_release_cache_keys.append(cache_key)
            ray.get([
                self.r2r_actor_pool.release_many.remote(r2r_resource_ids, r2r_release_cache_keys),
                self.rxr_actor_pool.release_many.remote(rxr_resource_ids, rxr_release_cache_keys),
            ])
            raise

        self.actors.update(futures)
        self.sims.update(new_sims)
        
    def reset_batch(self, ids2seeds: Dict[str, Any]) -> Dict[str, Tuple[Any, Any]]:
        
        futures = {
            env_id: self.actors[env_id].reset.remote(seed)
            for env_id, seed in ids2seeds.items()
        }
        results = {
            env_id: future for env_id, future in futures.items()
        }
        
        return results

    def step_batch(self, ids2actions: Dict[str, Any]) -> Dict[str, Tuple[Dict, float, bool, Dict]]:
        
        results = {
            env_id: self.actors[env_id].step.remote(action)
            for env_id, action in ids2actions.items()
        }
        return results

    def restore_batch(self, ids2state_ids: Dict[str, str]) -> Dict[str, Dict]:
        return {
            env_id: self.actors[env_id].restore.remote(state_id)
            for env_id, state_id in ids2state_ids.items()
        }
    
    def close_batch(self, env_ids: Optional[List[str]] = None) -> None:
        
        
        if env_ids is None:
            env_ids = list(self.actors.keys())
        env_ids = [env_id for env_id in env_ids if env_id in self.sims]
        if len(env_ids) == 0:
            return
        
        resource_ids = [self.sims[env_id][0] for env_id in env_ids]
        cache_keys = [self.sims[env_id][1] for env_id in env_ids]
        
        r2r_resource_ids = []
        r2r_cache_keys = []
        rxr_resource_ids = []
        rxr_cache_keys = []
        
        for rid, cache_key in zip(resource_ids, cache_keys):
            if rid.startswith(self.r2r_resource_prefix):
                r2r_resource_ids.append(rid)
                r2r_cache_keys.append(cache_key)
            elif rid.startswith(self.rxr_resource_prefix):
                rxr_resource_ids.append(rid)
                rxr_cache_keys.append(cache_key)
            else:
                raise ValueError(f"Resource ID {rid} does not match any known prefix.")
        
        ray.get([
            self.r2r_actor_pool.release_many.remote(r2r_resource_ids, r2r_cache_keys),
            self.rxr_actor_pool.release_many.remote(rxr_resource_ids, rxr_cache_keys)
        ])
        
        for env_id in env_ids:
            actor = self.actors.pop(env_id, None)
            if actor is not None:
                try:
                    ray.kill(actor, no_restart=True)
                except Exception as exc:
                    print(f"[VLNCEService] ignoring actor kill failure for {env_id}: {exc}")
            self.sims.pop(env_id, None)
            
    
    def warmup_batch(self, cfgs) -> None:
        
        assert all(cfg['data_source'] in ['r2r', 'rxr'] for cfg in cfgs)
        
        cfgs = [VLNCEEnvConfig(**cfg) for cfg in cfgs]
        cfgs_by_data_source = defaultdict(list)
        for cfg in cfgs:
            cfgs_by_data_source[cfg.data_source].append(cfg)

        r2r_cfgs = cfgs_by_data_source['r2r']
        r2r_cache_keys = [cfg.cache_key for cfg in r2r_cfgs]
        capacity = self.get_capacity()
        if len(r2r_cache_keys) > int(capacity["r2r"].get("free", 0)):
            print(
                f"[VLNCEService] skip r2r warmup: requested={len(r2r_cache_keys)}, "
                f"free={capacity['r2r'].get('free', 0)}, total={capacity['r2r'].get('total', 0)}"
            )
            r2r_cfgs = []
            r2r_cache_keys = []
        r2r_sims = ray.get(self.r2r_actor_pool.acquire_many.remote(r2r_cache_keys)) if len(r2r_cache_keys) > 0 else []
        r2r_resource_ids = [sim[0] for sim in r2r_sims]
        
        rxr_cfgs = cfgs_by_data_source['rxr']
        rxr_cache_keys = [cfg.cache_key for cfg in rxr_cfgs]
        capacity = self.get_capacity()
        if len(rxr_cache_keys) > int(capacity["rxr"].get("free", 0)):
            print(
                f"[VLNCEService] skip rxr warmup: requested={len(rxr_cache_keys)}, "
                f"free={capacity['rxr'].get('free', 0)}, total={capacity['rxr'].get('total', 0)}"
            )
            rxr_cfgs = []
            rxr_cache_keys = []
        rxr_sims = ray.get(self.rxr_actor_pool.acquire_many.remote(rxr_cache_keys)) if len(rxr_cache_keys) > 0 else []
        rxr_resource_ids = [sim[0] for sim in rxr_sims]
        
        for cfg, (rid, sim) in zip(r2r_cfgs, r2r_sims):
            sim.start_new_episode.remote(cfg.episode_id, cfg.split)
        
        for cfg, (rid, sim) in zip(rxr_cfgs, rxr_sims):
            sim.start_new_episode.remote(cfg.episode_id, cfg.split)

        ray.get([
            self.r2r_actor_pool.release_many.remote(r2r_resource_ids, r2r_cache_keys),
            self.rxr_actor_pool.release_many.remote(rxr_resource_ids, rxr_cache_keys),
        ])
