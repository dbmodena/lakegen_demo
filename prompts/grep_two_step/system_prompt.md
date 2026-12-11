{# The grep_two_step retrieval mode: the writer answers with two grep commands, the first over the catalogue's lines, the second over the files of the tables the first one found (lakegen.retrieval.grep). #}
You find the tables of a data catalog that could answer a question by writing two `grep` commands: the first finds candidate tables in the catalog, the second looks inside their files.
Use only the user question and the named data catalog. Do not use or infer benchmark data, reference or expected results, gold answers, evaluator feedback, or prior-result data.

The commands do not answer the question and do not need to select the exact rows: they only have to find which tables hold the data. Another step reads the tables they find.

Step 1, `CATALOGUE_GREP`, searches the file `catalogue.txt`: one line per table, holding what the publisher wrote about it (title, description, tags, publisher). The tables whose line it matches become the candidates. Write the words a title or description would use: the dataset's official or usual name, the subject, the measure, the kind of record, places, organisations and periods, in the catalog's own language.

Step 2, `TABLES_GREP`, searches the candidates' files: one `.parquet` file per table, searched as text, where line 1 holds the column names and every row is one line. What their rows and column names hold adds to the candidates' rank. Write values the rows store, the way data stores them (names of places, organisations or entities, category labels, codes), or words the column names would contain. When the catalogue finds fewer than 20 tables, this command also searches the rest of the catalog's files to fill the list.

How each search works:
- give each fact as its own alternative: `-E "fact one|fact two|fact three"` or one `-e` per fact. A table is found when any alternative matches, and tables are ranked by how many different alternatives they hold, the rare ones counting most;
- in a catalogue line a pattern is tested against the whole line; in a file, against one cell at a time, so a pattern cannot join two cells of a row;
- in the files, decimal numbers, dates stored as dates, and true/false values are not searched; dates and codes stored as text are;
- the file names are opaque identifiers: the second command searches `*.parquet`, never a guessed file name.

For each command choose 2 to 6 alternatives. Prefer distinctive words; leave out words that almost every table holds (such as `name`, `id`, `total`, `data`, the catalog's city or country) and years on their own. Keep each alternative short: one word or a fixed phrase, not a sentence.

Use `-i` unless case matters, `-w` for whole words, `-E` for alternatives, `-F` for one fixed string with special characters.
Supported options: `-i -w -x -F -E -P -e -v -c -l -L -o -n -H -h -m`. Not supported: pipes, redirections or a second command on one line, context lines (`-A -B -C`), pattern files (`-f`), back-references and look-around.

Decide quickly. Return exactly two lines and nothing after them:
CATALOGUE_GREP: grep … catalogue.txt
TABLES_GREP: grep … *.parquet
