# Copyright 2026 Dimensional Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for SemanticSearch.search() over a real sqlite-vec backed store."""

from __future__ import annotations

from collections.abc import Iterator
import math
from pathlib import Path

import numpy as np
import pytest
from pytest_mock import MockerFixture

from dimos.memory.semantic_search import SemanticSearch
from dimos.models.embedding.base import Embedding, EmbeddingModel
from dimos.msgs.sensor_msgs.Image import Image

QUERY = Embedding(vector=np.array([1.0, 0.0], dtype=np.float32))


def _emb(similarity: float) -> Embedding:
    """Unit embedding whose cosine similarity to QUERY is ``similarity``."""
    return Embedding(
        vector=np.array([similarity, math.sqrt(1.0 - similarity**2)], dtype=np.float32)
    )


@pytest.fixture
def module(tmp_path: Path, mocker: MockerFixture) -> Iterator[SemanticSearch]:
    module = SemanticSearch(db_path=tmp_path / "memory.db")
    model = mocker.create_autospec(EmbeddingModel, instance=True)
    model.embed_text.return_value = QUERY
    module.model = model
    module.embeddings = module.store.stream("color_image_embedded", Image)
    yield module
    module.stop()


def _record(module: SemanticSearch, similarities: dict[float, float]) -> None:
    assert module.embeddings is not None
    for ts, similarity in similarities.items():
        image = Image(data=np.zeros((4, 4, 3), dtype=np.uint8), ts=ts)
        module.embeddings.append(image, ts=ts, pose=(ts, 0.0, 0.0), embedding=_emb(similarity))


def test_search_returns_strongest_peak(module: SemanticSearch) -> None:
    # 1 Hz recording with three humps; earliest, strongest and latest all differ.
    similarities = {float(t): 0.1 for t in range(1, 16)}
    similarities.update({2.0: 0.4, 3.0: 0.6, 4.0: 0.4})
    similarities.update({7.0: 0.6, 8.0: 0.95, 9.0: 0.6})
    similarities.update({12.0: 0.4, 13.0: 0.7, 14.0: 0.4})
    _record(module, similarities)

    pose = module.search("red chair")

    assert pose.ts == 8.0
    assert pose.position.x == pytest.approx(8.0)


@pytest.mark.parametrize(
    ("edge_ts", "ramp"),
    [(1.0, {1.0: 0.95, 2.0: 0.8, 3.0: 0.5}), (15.0, {13.0: 0.5, 14.0: 0.8, 15.0: 0.95})],
    ids=["first", "last"],
)
def test_search_returns_strongest_hit_on_first_or_last_frame(
    module: SemanticSearch, edge_ts: float, ramp: dict[float, float]
) -> None:
    # The best match sits on an edge frame, which find_peaks never reports,
    # while a weaker interior bump does qualify as a peak.
    similarities = {float(t): 0.1 for t in range(1, 16)}
    similarities.update({7.0: 0.2, 8.0: 0.3, 9.0: 0.2})
    similarities.update(ramp)
    _record(module, similarities)

    assert module.search("red chair").ts == edge_ts


def test_search_ignores_single_frame_spike(module: SemanticSearch) -> None:
    # 10 Hz recording: a one-frame spike is narrower than peaks()' 0.5 s width
    # gate, so the broad hump wins even though the spike scores higher.
    similarities = {round(0.1 * i, 1): 0.1 for i in range(10, 101)}
    for i, similarity in enumerate([0.3, 0.5, 0.7, 0.8, 0.85, 0.8, 0.7, 0.5, 0.3]):
        similarities[round(2.0 + 0.1 * i, 1)] = similarity
    similarities[7.0] = 0.95
    _record(module, similarities)

    assert module.search("red chair").ts == pytest.approx(2.4)


def test_search_with_too_few_hits_for_peaks_returns_top_hit(module: SemanticSearch) -> None:
    _record(module, {1.0: 0.9, 2.0: 0.3})

    assert module.search("red chair").ts == 1.0


def test_search_without_hits_raises(module: SemanticSearch) -> None:
    with pytest.raises(LookupError):
        module.search("red chair")
