import unittest
from datetime import date
from io import BytesIO
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

from app import load_data, parse_dates, preprocess_data


class CohortTest(unittest.TestCase):
    def test_zero_activity_and_future_months(self):
        data = pd.DataFrame(
            {
                "user": ["001", "001", "001", "002", "003"],
                "day": pd.to_datetime(
                    ["2024-01-01", "2024-03-01", "2024-03-08", "2024-01-02", "2024-03-01"]
                ),
            }
        )
        retention, counts = preprocess_data(data, "user", "day", date(2024, 3, 31))
        jan, mar = pd.PeriodIndex(["2024-01", "2024-03"], freq="M")
        self.assertEqual(counts.loc[jan].to_list(), [2, 0, 1])
        self.assertEqual(retention.loc[jan].to_list(), [100, 0, 50])
        self.assertEqual(retention.loc[mar, 0], 100)
        self.assertTrue(pd.isna(retention.loc[mar, 1]))

    def test_cohort_is_calculated_per_user_and_segment(self):
        data = pd.DataFrame(
            {
                "user": ["a", "a", "a"],
                "day": pd.to_datetime(["2024-01-01", "2024-02-01", "2024-03-01"]),
                "plan": ["free", "premium", None],
            }
        )
        _, counts = preprocess_data(data, "user", "day", date(2024, 3, 31), "plan")
        for month, segment in [("2024-01", "free"), ("2024-02", "premium"), ("2024-03", "")]:
            self.assertEqual(counts.loc[(pd.Period(month, freq="M"), segment), 0], 1)

    def test_csv_preserves_identifiers_and_skips_invalid_dates(self):
        data = load_data(BytesIO(b"id,event_date\n001,2024-01-01\nNA,invalid\n,2024-03-01\n"))
        self.assertEqual(data["id"].iloc[:2].to_list(), ["001", "NA"])
        self.assertTrue(pd.isna(data["id"].iloc[2]))
        self.assertEqual(parse_dates(data["event_date"]).notna().to_list(), [True, False, True])
        self.assertFalse(parse_dates(pd.Series(["12345", "12346"])).notna().any())

    def test_example_chart_segment_and_partial_date_selection(self):
        app = AppTest.from_file(str(Path(__file__).with_name("app.py")), default_timeout=20).run()
        self.assertFalse(app.exception)
        self.assertEqual(app.metric[0].value, "500")
        self.assertEqual(len(app.get("plotly_chart")), 1)

        app.selectbox(key="segment").select("source")
        app.radio(key="display_type").set_value("Quantidade")
        app.run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.get("plotly_chart")), 1)

        app.date_input[0].set_value((date(2023, 3, 1),)).run()
        self.assertFalse(app.exception)
        self.assertFalse(app.get("plotly_chart"))

        app.date_input[0].set_value((date(2023, 3, 1), date(2023, 3, 31))).run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.get("plotly_chart")), 1)
        self.assertEqual(app.metric[2].value, "N/D")


if __name__ == "__main__":
    unittest.main()
