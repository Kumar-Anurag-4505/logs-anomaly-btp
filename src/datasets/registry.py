from typing import Any, Dict, Type
from src.datasets.base import DatasetLoader
from src.datasets.hdfs import HDFSDatasetLoader
from src.datasets.openstack import OpenStackDatasetLoader

DATASET_REGISTRY: Dict[int, Dict[str, Any]] = {
    1: {
        "name": "hdfs",
        "description": "Hadoop Distributed File System log dataset (HDFS_2k.log)",
        "loader_cls": HDFSDatasetLoader,
        "default_path": "data/HDFS/HDFS_2k.log",
    },
    2: {
        "name": "openstack",
        "description": "OpenStack cloud platform log dataset (OpenStack_2k.log)",
        "loader_cls": OpenStackDatasetLoader,
        "default_path": "data/OpenStack/OpenStack_2k.log",
    },
}


def get_dataset_loader(dataset_id: int, custom_path: str = None) -> DatasetLoader:
    """
    Factory function to instantiate a DatasetLoader given a numeric CLI identifier.
    """
    if dataset_id not in DATASET_REGISTRY:
        supported = ", ".join([f"{k} ({v['name']})" for k, v in DATASET_REGISTRY.items()])
        raise ValueError(
            f"Invalid dataset ID '{dataset_id}'. Supported dataset IDs: {supported}"
        )

    info = DATASET_REGISTRY[dataset_id]
    loader_cls: Type[DatasetLoader] = info["loader_cls"]
    data_path = custom_path if custom_path else info["default_path"]

    return loader_cls(data_path=data_path)
