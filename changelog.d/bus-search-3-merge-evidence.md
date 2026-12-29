### Fixed

- An unrelated memory no longer comes first in every search. Vector hits and word matches were merged by their place in the two lists only. An agent with a single vector got that one first for every question, however far off it was. With the `thorough` strategy an agent's own vector hits could push out every message that has no vector.
  - **What changes:** when the archive has word matches for the question, (1) a vector hit whose own archived message is not among them gets no extra weight for the kind of question, and (2) of two hits with the same merged score, one found both ways comes first and one found by its vector alone comes last.
  - **What stays:** without word matches, or without the archive among the sources, the order is exactly as before. No hit is removed. A close vector hit still comes near the top when it shares no word with the question.
  - **How to use it:** nothing to set. It applies to `taosmd.search`, `POST /search`, `GET /search`, `answer_context` and `retrieve()`. `mode="bm25"` is not affected.
  - **Upgrade and rollback:** no stored data changes. An older version simply ranks the old way again.
  - **Measured:** LoCoMo, 1,531 questions, search only, right message in the first five. `fast` hardly changes (0.566 before, 0.570 after). `thorough` changes its order: 0.564 before, 0.618 after, with 142 questions gained and 59 lost. When only every second message has a vector, `thorough` goes from 0.390 to 0.575 (324 gained, 40 lost).
  - **Limits:** an unrelated vector hit can still take second place, and a close one that shares no word with the question comes after the best word match, also when that match is weak. The order of results changes for existing stores.
