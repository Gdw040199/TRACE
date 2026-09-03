# Reuses the direct TSC-DiT training assets with OmniFlow-style explicit endpoint tasks.
from train.train_coupling_flow import main


if __name__ == "__main__":
    main("configs/any_stream_flow.json", require_any_stream=True)
