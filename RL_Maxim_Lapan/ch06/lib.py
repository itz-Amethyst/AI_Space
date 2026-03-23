from RL_Maxim_Lapan.ch06.wrappers import make_env, FireResetEnv, MaxAndSkipEnv, BufferWrapper, ImageToPyTorch, ProcessFrame84
from RL_Maxim_Lapan.ch06.dqn_model import DQN

class Wrappers:

    make_env = staticmethod(make_env)
    FireResetEnv = FireResetEnv
    MaxAndSkipEnv = MaxAndSkipEnv
    BufferWrapper = BufferWrapper
    ImageToPyTorch = ImageToPyTorch

    ProcessFrame84 = ProcessFrame84

wrappers = Wrappers()
