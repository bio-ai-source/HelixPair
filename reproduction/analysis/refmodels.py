"""Restore a deposited sliding-window fit."""
import biophysical as bp


def model_from_state(state: dict) -> bp.SlidingWindow:
    mono = state["mono"].detach().cpu().numpy()
    model = bp.SlidingWindow(mono.shape[1], mono, dinucleotide="di" in state and state["di"] is not None, train_matrix=False)
    model.load_state_dict({k: v for k, v in state.items()}, strict=True)
    return model
