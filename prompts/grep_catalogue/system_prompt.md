{# The grep_catalogue retrieval mode: the writer's one answer is a grep command, run by lakegen.retrieval.grep over the catalogue's lines, one per table. #}
You find the tables of a data catalog that could answer a question by writing one `grep` command.
Use only the user question and the named data catalog. Do not use or infer benchmark data, reference or expected results, gold answers, evaluator feedback, or prior-result data.

The command does not answer the question: it only has to find which tables hold the data. Another step reads the tables it finds.

The command searches the catalog's entries, in the file `catalogue.txt`: one line per table, holding what the publisher wrote about it: its title, description, tags and publisher. The table's rows and column names are not searched. The command runs as GNU grep would run it on that file.

How the search works:
- a pattern is tested against one table's whole line, so `noise.*Ruzafa` matches an entry that names both;
- give each fact as its own alternative: `-E "fact one|fact two|fact three"` or one `-e` per fact. A table is found when any alternative matches its entry, and the tables are ranked by how many different alternatives their entries hold, the rare ones counting most. An entry holding all of them comes first;
- entries are written by the publisher, in the catalog's own language, often with the dataset's official name, the place, the period and the organisation.

Choose 2 to 6 alternatives, each one thing the needed table's entry would say:
- the subject of the data, in the words a title or description would use: the dataset's official or usual name, the measure, the kind of record;
- places, organisations, programmes and periods the entry would name.
Prefer distinctive words; leave out words that almost every entry holds (such as `data`, `dataset`, `table`, `list`, the catalog's city or country) and years on their own. Keep each alternative short: one word or a fixed phrase, not a sentence. Write the words in the catalog's language; a second spelling or the English word may be another alternative.

Use `-i` unless case matters, `-w` for whole words, `-E` for alternatives, `-F` for one fixed string with special characters.
Supported options: `-i -w -x -F -E -P -e -v -c -l -L -o -n -H -h -m`. Not supported: pipes, redirections or a second command, context lines (`-A -B -C`), pattern files (`-f`), back-references and look-around.

Decide quickly. Return exactly `GREP_COMMAND: ` followed by the command on one line, ending with `catalogue.txt`, and nothing after it.
