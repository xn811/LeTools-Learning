from abc import ABC, abstractmethod


class PostTrainingEnvironment(ABC):
    @abstractmethod
    def reset(self, seed=None): ...

    @abstractmethod
    def step(self, action_chunk): ...

    @abstractmethod
    def finish_episode(self): ...

    @abstractmethod
    def close(self): ...
