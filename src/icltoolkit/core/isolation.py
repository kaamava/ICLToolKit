"""Group records connected by IDs, documents, or media."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable

from .types import DemoRecord, Query, Sample

Record = DemoRecord | Query | Sample


def resource_keys(item: Record, *, include_id: bool = True) -> set[str]:
    """Include media identities even when a group ID is present."""
    keys = {f"group:{item.effective_group_id}"}
    if include_id:
        keys.add(f"item:{item.id}")
    for field in ("group_id", "doc_id", "document_id", "image_group"):
        value = item.metadata.get(field)
        if value is not None and str(value).strip():
            keys.add(f"group:{value}")
    if item.metadata.get("image_id") is not None:
        keys.add(f"image_id:{item.metadata['image_id']}")
    for part in item.parts:
        if part.type == "image":
            keys.add(f"media:{part.media_content_identity()}")
            if part.image_id:
                keys.add(f"image_id:{part.image_id}")
    return keys


class ResourceIndex:
    """Index connected records using union by size."""

    def __init__(self, records: Iterable[Record]) -> None:
        self._parent: dict[str, str] = {}
        self._aliases: dict[str, set[str]] = defaultdict(set)
        sizes: dict[str, int] = {}
        ids: set[str] = set()
        for item in records:
            ids.add(item.id)
            root = f"item:{item.id}"
            if "source_local_id" in item.metadata:
                self._aliases[f"item:{item.metadata['source_local_id']}"].add(root)
            for key in resource_keys(item):
                root, other = self._find(root), self._find(key)
                if root == other:
                    continue
                if sizes.get(root, 1) < sizes.get(other, 1):
                    root, other = other, root
                self._parent[other] = root
                sizes[root] = sizes.get(root, 1) + sizes.pop(other, 1)

        self._members: dict[str, set[str]] = defaultdict(set)
        for item_id in ids:
            self._members[self._find(f"item:{item_id}")].add(item_id)

    def _find(self, key: str) -> str:
        while key in self._parent:
            parent = self._parent[key]
            self._parent[key] = self._parent.get(parent, parent)
            key = self._parent[key]
        return key

    def components(self) -> dict[str, str]:
        """Use the smallest ID in each group as its stable label."""
        labels = {}
        for members in self._members.values():
            label = min(members)
            labels.update(dict.fromkeys(members, label))
        return labels

    def excluded_ids(
        self,
        held_out: Iterable[Record] = (),
        *,
        ids: Iterable[str] = (),
        groups: Iterable[str] = (),
        include_id: bool = True,
    ) -> set[str]:
        keys = {f"item:{x}" for x in ids} | {f"group:{x}" for x in groups}
        for item in held_out:
            keys.update(resource_keys(item, include_id=include_id))
        # A bare local ID excludes all its aliases without connecting unrelated sources.
        for key in list(keys):
            keys.update(self._aliases.get(key, ()))
        excluded: set[str] = set()
        for root in {self._find(key) for key in keys}:
            excluded.update(self._members.get(root, ()))
        return excluded
