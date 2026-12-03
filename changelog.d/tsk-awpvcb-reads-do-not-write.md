### Fixed

- A search with an agent name the registry does not know (Python, GET and POST /search, /answer-context, the MCP search tool) no longer registers that agent or stores a recipe for it. The recipe is resolved in memory, with the same result as before. A registered agent with no applied recipe also keeps its librarian toggles and fan-out on the first search; before, the first search replaced them with the recipe's defaults. Ingest, explicit registration and explicit recipe apply behave as before.
