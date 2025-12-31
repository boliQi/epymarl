from functools import partial
import os
import numpy as np
import sys
from components.episode_buffer import EpisodeBatch
from envs import REGISTRY as env_REGISTRY
from envs import register_smac, register_smacv2
from role_assign.role_manager import RoleManager


class EpisodeRunner:
    def __init__(self, args, logger):
        self.args = args
        self.logger = logger
        self.batch_size = self.args.batch_size_run
        assert self.batch_size == 1

        # registering both smac and smacv2 causes a pysc2 error
        # --> dynamically register the needed env
        if self.args.env == "sc2":
            register_smac()
        elif self.args.env == "sc2v2":
            register_smacv2()

        self.env = env_REGISTRY[self.args.env](
            **self.args.env_args,
            common_reward=self.args.common_reward,
            reward_scalarisation=self.args.reward_scalarisation,
        )
        self.episode_limit = self.env.episode_limit

        self.env_info = self.env.get_env_info()

        self.role_manager = None

        if RoleManager and getattr(args, "use_llm_role", False):
            n_agents = self.env_info["n_agents"]
            # 现在可以安全获取 n_enemies
            n_enemies = self.env_info.get("n_enemies", n_agents)
            
            log_file = "llm_interaction_log.jsonl"
            if hasattr(args, "local_results_path"):
                log_file = os.path.join(args.local_results_path, log_file)

            self.role_manager = RoleManager(
                n_agents=n_agents,
                n_enemies=n_enemies,
                update_interval=getattr(args, "role_update_interval", 50),
                api_key=getattr(args, "llm_api_key", None),
                encoding_dim=getattr(args, "role_encoding_dim", 4),
                log_file=log_file
            )
            # print(f"[EpisodeRunner] RoleManager initialized: n_agents={n_agents}, interval={getattr(args, 'role_update_interval', 50)}", flush=True)  

        self.t = 0
        self.t_env = 0

        self.train_returns = []
        self.test_returns = []
        self.train_stats = {}
        self.test_stats = {}

        # Log the first run
        self.log_train_stats_t = -1000000
    
    def setup(self, scheme, groups, preprocess, mac):
        self.new_batch = partial(
            EpisodeBatch,
            scheme,
            groups,
            self.batch_size,
            self.episode_limit + 1,
            preprocess=preprocess,
            device=self.args.device,
        )
        self.mac = mac

    def get_env_info(self):
        return self.env.get_env_info()

    def save_replay(self):
        self.env.save_replay()

    def close_env(self):
        self.env.close()

    def reset(self):
        self.batch = self.new_batch()
        self.env.reset()
        pre_transition_data = {"state": [], "avail_actions": [], "obs": []}
        
        state = self.env.get_state()
        avail_actions = self.env.get_avail_actions()
        obs = self.env.get_obs()

        pre_transition_data["state"].append(state)
        pre_transition_data["avail_actions"].append(avail_actions)

        # === 处理初始观测 (t=0) ===
        if self.role_manager:
            # 传入 env_id=0（单环境）
            self.role_manager.update_roles(0, obs_list=obs, global_state=state, env_id=0)
            encodings = self.role_manager.get_all_encodings(env_id=0)
            obs = [np.concatenate([o, e]) for o, e in zip(obs, encodings)]
            # 更新 rolemanager 的状态
            self.role_manager.env_last_update_step[0] = 0  # Force role update at first step

        pre_transition_data["obs"].append(obs)

        self.batch.update(pre_transition_data, ts=0)
        self.t = 0
        self.env_steps_this_run = 0  # === [新增] 初始化步数计数 ===

    def run(self, test_mode=False):
        self.reset()
        # print(f"[DEBUG] Episode started. t_env={self.t_env}, test_mode={test_mode}", flush=True)  # 添加 test_mode
        # print(f"[DEBUG] Episode started. t_env={self.t_env}", flush=True)

        terminated = False
        if self.args.common_reward:
            episode_return = 0
        else:
            episode_return = np.zeros(self.args.n_agents)
        self.mac.init_hidden(batch_size=self.batch_size)

        while not terminated:
           # === 获取当前状态和观测 ===
            state = self.env.get_state()
            avail_actions = self.env.get_avail_actions()
            obs = self.env.get_obs()

            # === 拼接角色编码（与 reset 保持一致）===
            if self.role_manager:
                self.role_manager.update_roles(self.t, obs_list=obs, global_state=state, env_id=0)
                encodings = self.role_manager.get_all_encodings(env_id=0)
                obs = [np.concatenate([o, e]) for o, e in zip(obs, encodings)]

            pre_transition_data = {
                "state": [state],
                "avail_actions": [avail_actions],
                "obs": [obs],  # 已拼接角色编码
            }

            self.batch.update(pre_transition_data, ts=self.t)

            # Pass the entire batch of experiences up till now to the agents
            # Receive the actions for each agent at this timestep in a batch of size 1
            actions = self.mac.select_actions(
                self.batch, t_ep=self.t, t_env=self.t_env, test_mode=test_mode
            )

            _, reward, terminated, truncated, env_info = self.env.step(actions[0])
            terminated = terminated or truncated

            # === [调试] 打印 episode 进度 ===
            # if self.t % 20 == 0:
            #     print(f"[DEBUG] Episode step {self.t}, terminated={terminated}, truncated={truncated}", flush=True)

            if test_mode and self.args.render:
                self.env.render()
            episode_return += reward

            if not test_mode:
                self.env_steps_this_run += 1  # === [新增] 计数环境步数 ===

            post_transition_data = {
                "actions": actions,
                "terminated": [(terminated != env_info.get("episode_limit", False),)],
            }
            if self.args.common_reward:
                post_transition_data["reward"] = [(reward,)]
            else:
                post_transition_data["reward"] = [tuple(reward)]

            self.batch.update(post_transition_data, ts=self.t)

            self.t += 1

            if self.t > self.episode_limit + 10:
                print(f"[ERROR] Episode exceeded limit! t={self.t}, limit={self.episode_limit}", flush=True)
                break
        
        # print(f"[DEBUG] Episode ended at step {self.t}, terminated={terminated}", flush=True)
        # === last_data 也需要拼接 ===
        state = self.env.get_state()
        avail_actions = self.env.get_avail_actions()
        obs = self.env.get_obs()

        if self.role_manager:
            encodings = self.role_manager.get_all_encodings(env_id=0)
            obs = [np.concatenate([o, e]) for o, e in zip(obs, encodings)]

        last_data = {
            "state": [state],
            "avail_actions": [avail_actions],
            "obs": [obs],
        }
        if test_mode and self.args.render:
            print(f"Episode return: {episode_return}")
        self.batch.update(last_data, ts=self.t)

        # Select actions in the last stored state
        actions = self.mac.select_actions(
            self.batch, t_ep=self.t, t_env=self.t_env, test_mode=test_mode
        )
        self.batch.update({"actions": actions}, ts=self.t)

        cur_stats = self.test_stats if test_mode else self.train_stats
        cur_returns = self.test_returns if test_mode else self.train_returns
        log_prefix = "test_" if test_mode else ""
        cur_stats.update(
            {
                k: cur_stats.get(k, 0) + env_info.get(k, 0)
                for k in set(cur_stats) | set(env_info)
            }
        )
        cur_stats["n_episodes"] = 1 + cur_stats.get("n_episodes", 0)
        cur_stats["ep_length"] = self.t + cur_stats.get("ep_length", 0)

        if not test_mode:
            print(f"[*] Episode done. t_env updated to {self.t_env}", flush=True)
            self.t_env += self.t
            if self.role_manager:
                self.role_manager.env_step = self.t_env
                # print(f"[*] rolemanager. t_env updated to {self.t_env}", flush=True)
        # =====================================================

        cur_returns.append(episode_return)

        if test_mode and (len(self.test_returns) == self.args.test_nepisode):
            self._log(cur_returns, cur_stats, log_prefix)
        elif self.t_env - self.log_train_stats_t >= self.args.runner_log_interval:
            self._log(cur_returns, cur_stats, log_prefix)
            if hasattr(self.mac.action_selector, "epsilon"):
                self.logger.log_stat(
                    "epsilon", self.mac.action_selector.epsilon, self.t_env
                )
            self.log_train_stats_t = self.t_env

        return self.batch

    def _log(self, returns, stats, prefix):
        if self.args.common_reward:
            self.logger.log_stat(prefix + "return_mean", np.mean(returns), self.t_env)
            self.logger.log_stat(prefix + "return_std", np.std(returns), self.t_env)
        else:
            for i in range(self.args.n_agents):
                self.logger.log_stat(
                    prefix + f"agent_{i}_return_mean",
                    np.array(returns)[:, i].mean(),
                    self.t_env,
                )
                self.logger.log_stat(
                    prefix + f"agent_{i}_return_std",
                    np.array(returns)[:, i].std(),
                    self.t_env,
                )
            total_returns = np.array(returns).sum(axis=-1)
            self.logger.log_stat(
                prefix + "total_return_mean", total_returns.mean(), self.t_env
            )
            self.logger.log_stat(
                prefix + "total_return_std", total_returns.std(), self.t_env
            )
        returns.clear()

        for k, v in stats.items():
            if k != "n_episodes":
                self.logger.log_stat(
                    prefix + k + "_mean", v / stats["n_episodes"], self.t_env
                )
        stats.clear()
