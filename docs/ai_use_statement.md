# AI-use statement

Tools used, what for, and how the output was checked. Updated at M2; to be completed before M5.

| Tool | Used for | How output was checked |
| --- | --- | --- |
| Claude (Anthropic) | Explaining Git and pull-request steps; drafting issues, CONTRIBUTING, ROADMAP and the requirements and design documents | Read and edited by Adham; links and diagrams opened and compared with the issues |
| Claude (Anthropic) | Helping to write and debug the sample builder, the database loader, the SQLite schema and their pytest tests | Run by the team with `pytest` (13 tests pass) and by GitHub Actions; the loader was run on the real PaySim sample and the row and fraud counts were compared with the CSV |
| Claude (Anthropic) | Reviewing the schema against the ER diagram and the 3NF explanation | Each table and column was compared with the code by the author, and every member explains the parts they own at the viva |

No data was invented. All results come from running the project's own code on the PaySim dataset.
