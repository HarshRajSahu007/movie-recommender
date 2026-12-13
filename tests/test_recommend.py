import unittest
from unittest.mock import patch

import pandas as pd
from scipy import sparse

from backend import main


class RecommendTests(unittest.TestCase):
    def test_title_uses_row_position_not_movie_id(self):
        movies = pd.DataFrame(
            {
                "movie_id": [19995, 10, 0],
                "title": ["Avatar", "Similar", "Other"],
                "year": [2009, 2010, 2011],
            }
        )
        vectors = sparse.csr_matrix([[1, 0], [1, 0], [0, 1]])
        with (
            patch.object(main, "movies", movies),
            patch.object(main, "VECTORS_NPZ", vectors),
            patch.object(main, "row_of", {19995: 0, 10: 1, 0: 2}),
            patch.object(main, "poster_url", return_value=None),
        ):
            result = main.reccommend(19995, 1)

        self.assertEqual(result["movie"], {"movie_id": 19995, "title": "Avatar"})
        self.assertEqual(result["recommendations"][0]["movie_id"], 10)


if __name__ == "__main__":
    unittest.main()
