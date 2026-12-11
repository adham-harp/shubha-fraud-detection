# Individual contributions table (final report, Appendix D item 12)

Date: 2026-12-11. Status: drafted from the Git history; each member must complete their last column and the team must confirm the table before M5.

## Read this first

- **Commit counts are not a measure of effort or of quality.** One commit can be a one-line fix or a whole module; a member can contribute a lot without a commit (design, review, testing by hand, meetings, writing text that a teammate committed). Counts also include the "Merge pull request" commits that GitHub creates for whoever pressed the merge button.
- The course rubric (C6, "contribution evidence") looks at three things together: the peer evaluations, the Git history and the weekly progress log. The viva is the other evidence: each member must explain the work they claim as their own. This table is the Git part only.
- Nothing in the last column was written by anyone but the member. It is empty on purpose until they fill it in. Do not fill it for a teammate.

## How the numbers were produced

All numbers come from the local copy of `origin/main` at commit `db14e3e` (the merge of pull request #51; the latest commit on `main` on 2026-12-11), on 2026-12-11. A member's totals are the sum over all of their git identities.

| What | Command |
| --- | --- |
| Commits per identity (name and email), merges included | `git shortlog -sne origin/main` |
| Commits per identity, merge commits left out | `git shortlog -sne --no-merges origin/main` |
| Total commits and total without merges | `git log origin/main --oneline \| wc -l` gives 109; `git log origin/main --no-merges --oneline \| wc -l` gives 66 |
| First and last commit date per identity | `git log origin/main --format='%an <%ae>\|%ad' --date=short`, then the earliest and latest date per identity |
| Pull requests whose commits an identity wrote | for each merge commit `M`: `git log --no-merges --format=%an M^1..M^2` |
| Merged pull requests | `git log origin/main --grep='Merge pull request' --format=%s` (40 merge commits, pull requests #5 to #53) |

The mapping of identities to members is an assumption that the team must confirm (see the notes below the table).

Update on 2026-12-11 for the final report: the branch that holds the M5 documents (base commit `e4ccb33`) has 122 commits, 79 without merges, checked with `git log --oneline | wc -l` and `git log --no-merges --oneline | wc -l`. The 13 commits added since `db14e3e` are all under Adham's identities (`git shortlog -sne --no-merges` gives 33 + 13 + 11 + 6 + 5 = 68 for Adham, 4 + 2 = 6 for Abdelrahman, 3 for Nasr and 2 for Fathy, the same as above). The table below keeps the numbers at `db14e3e`.

## Git identities

| Git name and email | Commits (all) | Commits (no merges) | First and last commit date | Member |
| --- | ---: | ---: | --- | --- |
| `Adham Harp <a.mohammed2400517@badyauni.edu.eg>` | 45 | 6 | 2026-11-06 to 2026-12-11 | Adham |
| `adham-harp <Adhamharp994@gmail.com>` | 21 | 20 | 2026-12-06 to 2026-12-11 | Adham |
| `Adham Harp <Adhamharp994@gmail.com>` | 13 | 11 | 2026-11-26 to 2026-12-06 | Adham |
| `adham107harp <Adhamharp994@gmail.com>` | 13 | 13 | 2026-11-07 to 2026-11-11 | Adham |
| `adham107harp <a.mohammed2400517@badyauni.edu.eg>` | 5 | 5 | 2026-11-03 to 2026-11-06 | Adham |
| `FathyAhmed-1 <fathyahmeddd2005@gmail.com>` | 2 | 2 | 2026-11-11 to 2026-11-30 | Fathy Ahmed |
| `nasr-youssef <mostafayouss818@gmail.com>` | 3 | 3 | 2026-11-11 to 2026-11-28 | Nasr Yousef |
| `Abdelrahman Ahmed <bodadaana12361@gmail.com>` | 5 | 4 | 2026-11-10 | Abdelrahman Ahmed |
| `bodadaana12361-bot <bodadaana12361@gmail.com>` | 2 | 2 | 2026-12-01 | Abdelrahman Ahmed (same email address as the line above; Abdelrahman to confirm) |

Notes:

- Adham appears under five identities: three names (`Adham Harp`, `adham107harp` and `adham-harp`) and two email addresses (`a.mohammed2400517@badyauni.edu.eg`, `Adhamharp994@gmail.com`). The change from `adham107harp` to `adham-harp` is a GitHub user rename; the repository address in `CONTRIBUTING.md` already uses the new name. Adham to confirm that all five are his.
- Most of the 45 + 5 commits under the university email are the "Merge pull request" commits that GitHub makes when a pull request is merged in the browser (39 of the 45 are merges): they show who merged, not who wrote the code. The 6 + 5 non-merge commits under that email are real work commits.
- The one merge commit authored by `Abdelrahman Ahmed` ("Merge pull request #32 from adham-harp/main", 2026-12-01) is counted in his 5.
- Git records only the committer identity set on the machine. If a member committed from a machine with another configuration, or a teammate committed their files for them, the history shows the committer, not necessarily the author of the idea. Say so in the last column if it applies to you.

## Table per member

| Member and lead role | Git identities | Commits (all / no merges) | Pull requests with the member's own commits | Other contributions not visible in git (to be filled by the member) |
| --- | --- | --- | --- | --- |
| Adham, project manager and quality and documentation lead | the five `Adham` / `adham-harp` / `adham107harp` identities above | 97 / 55 | Most of the 40 pull requests, for example #5, #7, #8, #10 to #12, #14, #15, #17, #19, #20, #25 to #28, #36 to #45 and #47 to #53; also one commit in #13 | To be filled by Adham |
| Fathy Ahmed, data and statistics lead | `FathyAhmed-1` | 2 / 2 | #16 (cleaning script, data dictionary, inspection and EDA notebooks), #30 (statistics: Welch, Mann-Whitney, chi-square, Wilson intervals, effect sizes) | To be filled by Fathy |
| Nasr Yousef, AI lead | `nasr-youssef` | 3 / 3 | #18 (Naive Bayes skeleton, features, first fraud rules, AI-use note), #29 (model evaluation, rules, training script and results) | To be filled by Nasr |
| Abdelrahman Ahmed, database and web lead | `Abdelrahman Ahmed`, `bodadaana12361-bot` | 7 / 6 | #13 (SQLite schema with 5 tables, schema tests, ER diagram source, 3NF explanation), #34 (scoring API files and tests) | To be filled by Abdelrahman |

Sums: 97 + 2 + 3 + 7 = 109 commits, and 55 + 2 + 3 + 6 = 66 without merges, which match the totals above.

## What the Git history shows, stated plainly

- Git shows 55 non-merge commits under Adham's identities, 6 under Abdelrahman's, 3 under Nasr's and 2 under Fathy's. The last commit on `main` by Abdelrahman is dated 2026-12-01, by Fathy 2026-11-30 and by Nasr 2026-11-28; none of the three has a commit on `main` after 2026-12-01. This is what `git shortlog` prints; it does not say what the members did outside Git.
- The course says that every member must code, commit and explain their work, and that "every member commits" is part of the process criterion. The team should talk about this before M5, and each member should add what is missing from Git in the last column of the table above, in their own words and with facts that can be checked (an issue, a pull request review, a document, a test they ran). Do not create commits only to change the counts: the viva checks that each member can explain what they claim.
- Pull-request reviews and issue comments are on GitHub, not in `git log`. If the repository's pull-request page shows reviews by a member, that is further evidence and the member can add it.
- The weekly log (`docs/progress_log.md`) and the peer evaluations (confidential, `docs/peer_evaluation_template.md`) are the other written evidence.
