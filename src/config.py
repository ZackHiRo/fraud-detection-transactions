from dataclasses import dataclass

@dataclass
class TrainConfig:
    target: str = "is_fraud"
    test_size: float = 0.2
    random_state: int = 42
    cv_folds: int = 5
    # class weights to counter imbalance (tune later)
    class_weight_pos: float = 100.0
