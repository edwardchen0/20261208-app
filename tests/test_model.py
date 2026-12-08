import unittest
import pandas as pd
from model import clean_data, train_model, predict_survival


class ModelTests(unittest.TestCase):
    def setUp(self):
        self.raw = pd.DataFrame([
            dict(pclass=1 + i % 3, sex="male" if i % 2 else "female",
                 age=None if i % 7 == 0 else 20 + i, sibsp=i % 3,
                 parch=i % 2, fare=10 + i * 2, embarked=None if i % 5 == 0 else "S",
                 survived=1 - i % 2, alive="yes" if i % 2 == 0 else "no")
            for i in range(40)
        ])

    def test_clean(self):
        self.raw.loc[0, "age"] = -5
        self.raw.loc[1, "survived"] = 9
        self.raw.loc[2, "pclass"] = 8
        df = clean_data(self.raw)
        self.assertEqual(len(df), 39)
        self.assertNotIn("alive", df.columns)
        self.assertTrue(pd.isna(df.loc[0, "age"]))
        self.assertTrue(pd.isna(df.loc[1, "pclass"]))

    def test_training_and_prediction(self):
        df = clean_data(self.raw)
        model, metrics = train_model(df)
        self.assertEqual(metrics["train_size"], 32)
        self.assertEqual(metrics["test_size"], 8)
        self.assertTrue(0 <= metrics["accuracy"] <= 1)
        p = predict_survival(model, dict(pclass=1, sex="female", age=25, sibsp=0, parch=0, fare=80, embarked="C"))
        self.assertTrue(0 <= p <= 1)


if __name__ == "__main__":
    unittest.main()
