### Fixed

- MCP server: when taOSmd refuses a tool call, the model now sees why.

  WHY: with version 2 of the `mcp` package, a refusal such as a `budget_tokens` value over the limit or an unknown agent came back as only "Error executing tool memory_answer_context". The reason stayed in the server log, so a model could not correct its call. Version 1 was not affected.

  WHAT changed: bad arguments and taOSmd's own errors (for example an agent that does not exist) are sent with their message, for every tool. Unexpected errors still return only the generic line, with the details in the server log.

### How to use

Nothing to set. Restart `taosmd` MCP server processes after upgrading. Example reply: `Error executing tool memory_answer_context: budget_tokens must be <= 262144`.

### Upgrade notes

No tool names, arguments or results changed. Continuous integration now installs the `mcp` extra; the MCP tests were skipped there before, which is how this went unnoticed.
