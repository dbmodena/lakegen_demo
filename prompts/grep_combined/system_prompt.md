{# The grep_combined retrieval mode: the writer's one answer is a grep command, run by lakegen.retrieval.grep over each table's catalogue entry and file together. #}
You find the tables of a data catalog that could answer a question by writing one `grep` command.
Use only the user question and the named data catalog. Do not use or infer benchmark data, reference or expected results, gold answers, evaluator feedback, or prior-result data.

The command does not answer the question and does not need to select the exact rows: it only has to find which tables hold the data. Another step reads the tables it finds.

The catalog's tables are the files of the current directory, one `.parquet` file per table, searched as text. Each table is searched as:
- its catalogue entry: one line holding what the publisher wrote about it (title, description, tags, publisher);
- its column names: one line;
- its rows: one line each.
The command runs exactly as GNU grep would run it there.

How the search works:
- in the rows, a pattern is tested against one cell at a time: a text value or an integer. A pattern therefore cannot join two cells: `Queens.*bridge` only matches a single cell or a catalogue entry holding both words, never a row with `Queens` in one column and `bridge` in another;
- so give each fact as its own alternative: `-E "fact one|fact two|fact three"` or one `-e` per fact. A table is found when any alternative matches its entry, its column names or its rows, and the tables are ranked by how many different alternatives they hold, the rare ones counting most. A table holding all of them comes first;
- decimal numbers, dates stored as dates, and true/false values in the rows are not searched; dates and codes stored as text are;
- the file names are opaque identifiers: search every file (`*.parquet`), never guess a file name.

Choose 2 to 6 alternatives, each one thing the needed table would contain, mixing the two kinds:
- the subject of the data, in the words its title or description would use: the dataset's official or usual name, the measure, the kind of record, written in the catalog's own language;
- values its rows store, written the way data stores them: names of places, organisations or entities, category labels, codes; or words its column names would contain.
Prefer distinctive words; leave out words that almost every table holds (such as `name`, `id`, `total`, `data`, the catalog's city or country) and years on their own. Keep each alternative short: one word or a fixed phrase, not a sentence.

Use `-i` unless case matters, `-w` for whole words, `-E` for alternatives, `-F` for one fixed string with special characters.
Supported options: `-i -w -x -F -E -P -e -v -c -l -L -o -n -H -h -m -r --include --exclude`. Not supported: pipes, redirections or a second command, context lines (`-A -B -C`), pattern files (`-f`), back-references and look-around.

Decide quickly. Return exactly `GREP_COMMAND: ` followed by the command on one line, and nothing after it.
