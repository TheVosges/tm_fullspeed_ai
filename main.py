
def main():
    env = CustomTrackManiaEnv()
    actor = CustomActor(env)
    trainer = CustomTrainer(actor)

    for episode in range(num_episodes):
        state = env.reset()
        done = False
        while not done:
            action = actor.select_action(state)
            next_state, reward, done, info = env.step(action)
            trainer.train_step((state, action, reward, next_state, done))
            state = next_state

if __name__ == "__main__":
    main()