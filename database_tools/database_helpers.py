import pandas as pd
from pathlib import Path
import sqlite3
from typing import Any


class DbAccess:
    def __init__(
            self,
            db_dir: str
    ):
        """
        Initializing the connection object from the database directory
        """
        # initialize directory as a path
        self.db_path = Path(db_dir)
        self.con = sqlite3.connect(db_dir)

        # check if path is valid or not
        self.validate_db_existence()

        return

    def validate_db_existence(
            self
    ) -> bool:
        """
        Checks if the db exists, return False if it does not
        """
        try:
            return self.db_path.exists()
        except Exception as e:
            raise RuntimeError(f"database you passed the directory for does not exist: {e}")

    def read_table(
            self,
            table: str,
            **filters
    ) -> pd.DataFrame:
        """
        Reads a table into a pandas dataframe with optional SQL filters.
        """
        try:
            # build the base select query for the requested table
            base_query = f'SELECT * FROM "{table}"'

            # initialize empty list to store parameter values for safe substitution
            params = []

            # check if user passed any filter keyword arguments
            if filters:
                # initialize empty list to store sql condition strings
                conditions = []

                # iterate through each filter key-value pair
                for col, val in filters.items():
                    # append a parameterized equality condition for the column
                    conditions.append(f'"{col}" = ?')

                    # append the corresponding value to params list
                    params.append(val)

                # join all conditions using AND to form the WHERE clause
                where_clause = " WHERE " + " AND ".join(conditions)

                # concatenate base query and where clause
                query = base_query + where_clause

            else:
                # if no filters provided, query is just the base select
                query = base_query

            # execute parameterized sql query and load result into pandas dataframe
            df = pd.read_sql_query(query, self.con, params=params)

            # return the filtered dataframe
            return df

        except Exception as e:
            # raise custom error with context if query fails
            raise ValueError(f"unable to resolve table: {table} into pandas dataframe, exception raised: {e}")

    def replace_rows(
            self,
            table: str,
            df: Any,
            **filters
    ) -> None:
        """
        Replaces all rows matching the given filters with the rows in the provided DataFrame.
        Operates atomically - either both the delete and insert succeed, or neither does.
        """
        if not filters:
            raise ValueError("at least one filter must be provided to prevent accidental full table replacement")

        # build parameterized DELETE query using the same filter logic as read_table
        conditions = []
        params = []
        for col, val in filters.items():
            conditions.append(f'"{col}" = ?')
            params.append(val)

        where_clause = " WHERE " + " AND ".join(conditions)
        delete_query = f'DELETE FROM "{table}"' + where_clause

        try:
            # use a cursor so delete + insert are wrapped in a single atomic transaction
            with self.con:
                cursor = self.con.cursor()

                # delete all rows matching the filters
                cursor.execute(delete_query, params)

                # insert the new rows from the dataframe
                df.to_sql(
                    name=table,
                    con=self.con,
                    if_exists="append",  # table already exists, just append the new rows
                    index=False  # don't write the dataframe index as a column
                )

        except Exception as e:
            raise RuntimeError(
                f"failed to replace rows in table '{table}' "
                f"with filters {filters}: {e}"
            )

    def delete_rows(self, table: str, **filters) -> None:
        if not filters:
            raise ValueError("at least one filter must be provided to prevent accidental full table deletion")

        conditions = []
        params = []
        for col, val in filters.items():
            conditions.append(f'"{col}" = ?')
            params.append(val)

        delete_query = f'DELETE FROM "{table}"' + " WHERE " + " AND ".join(conditions)

        try:
            with self.con:
                self.con.execute(delete_query, params)
        except Exception as e:
            raise RuntimeError(f"failed to delete rows from table '{table}' with filters {filters}: {e}")
