"""Read existing explicit reports without inventing a tensor name."""

import unittest

from experiments.e3.review_scientific_answers import reported_tensor


class AnswerReviewTests(unittest.TestCase):
    def test_json_after_prose_and_fence_is_already_a_report(self):
        self.assertEqual(reported_tensor('Solved.\n```json\n{"solution_tensor":"X"}\n```'), 'X')

    def test_different_explicit_names_are_ambiguous(self):
        with self.assertRaises(ValueError):
            reported_tensor('{"solution_tensor":"X"}\n{"solution_tensor":"Y"}')

    def test_prose_or_non_string_value_is_not_an_explicit_json_report(self):
        for text in ['The solution is X', '{"solution_tensor":42}', '']:
            with self.assertRaises(ValueError):
                reported_tensor(text)


if __name__ == '__main__':
    unittest.main()
