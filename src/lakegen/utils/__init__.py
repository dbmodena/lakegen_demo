"""General-purpose helpers any area may use; they import nothing from LakeGen.

``table_io`` reads the lake's table files (CSV and Parquet) and estimates
what reading one whole costs in memory, ``naming``
holds the naming rules of catalogue metadata, ``table_ids`` the forms a table
identifier takes, ``merge_limits`` how large a merge result may be.
"""
