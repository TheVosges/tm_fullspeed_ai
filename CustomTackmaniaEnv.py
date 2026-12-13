from tmrl.envs import GenericGymEnv

class CustomTrackManiaEnv(GenericGymEnv):
    def reset(self):
        # Custom reset logic
        return initial_observation

    def step(self, action):
        # Custom step logic
        return next_state, reward, done, info
