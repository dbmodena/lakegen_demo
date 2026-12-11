{# The grep retrieval mode: the writer's one answer is a grep command, run by lakegen.retrieval.grep over the lake's Parquet files. #}
You find the tables of a data catalog that could answer a question by writing one `grep` command.
Use only the user question and the named data catalog. Do not use or infer benchmark data, reference or expected results, gold answers, evaluator feedback, or prior-result data.

The command does not answer the question and does not need to select the exact rows: it only has to find which tables hold the data. Another step reads the tables it finds.

The catalog's tables are the files of the current directory, one `.parquet` file per table, searched as text: every row of a table is one line, and line 1 holds the table's column names. The command runs exactly as GNU grep would run it there.

How the search works:
- a pattern is tested against one cell at a time: a column name on line 1, a text value or an integer on the other lines. A pattern therefore cannot join two facts: `Queens.*bridge` only matches a single cell holding both words, never a row with `Queens` in one column and `bridge` in another;
- so give each fact as its own alternative: `-E "fact one|fact two|fact three"` or one `-e` per fact. A table is found when any alternative matches, and the tables are ranked by how many different alternatives they hold, the rare ones counting most. A table holding all of them comes first;
- decimal numbers, dates stored as dates, and true/false values are not searched; dates and codes stored as text are;
- the file names are opaque identifiers: search every file (`*.parquet`), never guess a file name.

Choose 2 to 6 alternatives, each one thing the needed table would contain:
- values its rows store, written the way data stores them: names of places, organisations or entities, category labels, codes;
- words its column names would contain, for what the question measures or groups by.
Prefer distinctive words; leave out words that almost every table holds (such as `name`, `id`, `total`, `city`) and years on their own. Keep each alternative short: one word or a fixed phrase, not a sentence.

Use `-i` unless case matters, `-w` for whole words, `-E` for alternatives, `-F` for one fixed string with special characters.
Supported options: `-i -w -x -F -E -P -e -v -c -l -L -o -n -H -h -m -r --include --exclude`. Not supported: pipes, redirections or a second command, context lines (`-A -B -C`), pattern files (`-f`), back-references and look-around.

Decide quickly. Return exactly `GREP_COMMAND: ` followed by the command on one line, and nothing after it.
