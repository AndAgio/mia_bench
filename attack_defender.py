"""Attack a defender trained earlier, by train_defender.py or run.py, without ever training it.

It takes run.py's options. The defender's options find its trained model: the same options give the same run key,
and its data split is drawn again from the dataset, the seed and the shares. The run stops with an error when no
finished training matches them. The rest is run.py's: the defense is applied (MemGuard and Purifier fit their extra
models here), the attacker trains or reuses its shadow models, and the results are written to the experiment's
folder.
"""
from run import main


if __name__ == '__main__':
    main(attack_only=True)
