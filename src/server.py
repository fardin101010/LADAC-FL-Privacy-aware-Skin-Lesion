from aggregation import (
    fedavg,
    quality_weighted_fedavg,
    quality_similarity_weighted_fedavg,
)


class FLServer:
    def __init__(self, model, aggregation_type="fedavg"):
        self.model = model
        self.aggregation_type = aggregation_type

    def get_global_weights(self):
        return self.model.state_dict()

    def set_global_weights(self, state_dict):
        self.model.load_state_dict(state_dict)

    def aggregate(self, updates):
        """
        updates format:
        [
            {
                "weights": state_dict,
                "num_samples": int,
                "val_macro_f1": float,      # optional
                "similarity": float         # optional
            },
            ...
        ]
        """
        if len(updates) == 0:
            raise ValueError("No client updates received for aggregation.")

        if self.aggregation_type == "fedavg":
            new_state = fedavg(updates)

        elif self.aggregation_type == "quality":
            new_state = quality_weighted_fedavg(updates)

        elif self.aggregation_type == "quality_similarity":
            new_state = quality_similarity_weighted_fedavg(updates)

        else:
            raise ValueError(
                f"Unknown aggregation_type: {self.aggregation_type}. "
                f"Choose from ['fedavg', 'quality', 'quality_similarity']"
            )

        self.model.load_state_dict(new_state)
        return new_state