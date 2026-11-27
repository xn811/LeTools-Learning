from abc import ABC, abstractmethod


class Reward(ABC):
    @abstractmethod
    def reset(self): ...

    @abstractmethod
    def compute(self, success: bool, physical_step: bool = True): ...
