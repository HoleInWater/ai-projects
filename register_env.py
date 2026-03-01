from gym.envs.registration import register

register(
    id='BlockBlast-v0',  # The unique ID for your environment
    entry_point='blockblast:BlockBlastEnv',  # Adjust this path if your class is located somewhere else
)
