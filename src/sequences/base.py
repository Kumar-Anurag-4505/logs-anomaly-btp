from abc import ABC, abstractmethod
from typing import Any, Dict, List, Tuple
import numpy as np
from src.parsers.base import ParsedRecord


class BaseSequenceBuilder(ABC):
    """
    Abstract Base Class for sequence builders.
    Slices raw embedding matrices into structured sequence arrays for downstream models.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Returns canonical name of sequence builder strategy."""
        pass

    @abstractmethod
    def build_sequences(
        self,
        embeddings: np.ndarray,
        records: List[ParsedRecord] = None,
    ) -> Tuple[np.ndarray, List[Dict[str, Any]], Dict[str, Any]]:
        """
        Slices a 2D embedding matrix [N, D] into a 3D sequence array [num_sequences, window_size, D].

        Returns:
            Tuple of (sequences_array, index_mapping_list, sequence_metadata_dict)
        """
        pass
