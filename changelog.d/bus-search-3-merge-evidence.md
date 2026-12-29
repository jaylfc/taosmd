### Fixed

- An unrelated memory no longer comes first in every search. Vector hits and word matches were merged by their place in the two lists only. An agent with a single vector got that one first for every question, however far off it was. With the `thorough` strategy an agent's own vector hits could push out every message that has no vector.
  - **What changes:** when the archive has word matches for the question, (1) a vector hit whose own text did not match gets no extra weight for the kind of question, and (2) two hits with the same merged score are ordered by their own score.
  - **What stays:** without word matches, or without the archive among the sources, the order is exactly as before. No hit is removed. A close vector hit still comes near the top when it shares no word with the question.
  - **How to use it:** nothing to set. It applies to `taosmd.search`, `POST /search`, `GET /search`, `answer_context` and `retrieve()`. `mode="bm25"` is not affected.
  - **Upgrade and rollback:** no stored data changes. An older version simply ranks the old way again.
  - **Limits:** an unrelated vector hit can still take second place. The order of results changes for existing stores.
