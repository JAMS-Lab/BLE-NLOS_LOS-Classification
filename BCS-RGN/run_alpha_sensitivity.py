from experiments.training import run


if __name__ == "__main__":
    run((0.001, 0.005, 0.05, 0.1, 0.5, 1.0), sensitivity=True)
