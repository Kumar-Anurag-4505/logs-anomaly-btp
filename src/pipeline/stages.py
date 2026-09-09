from enum import IntEnum


class PipelineStage(IntEnum):
    """Pipeline Stage Hierarchy."""

    START = 0
    DATASET_LOADED = 1
    PARSER_COMPLETE = 2
    EMBEDDINGS_COMPLETE = 3
    SEQUENCES_COMPLETE = 4
    TRAINING_COMPLETE = 5
    EVALUATION_COMPLETE = 6

