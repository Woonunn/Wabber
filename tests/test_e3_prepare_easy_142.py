"""Check uniqueness, difficulty bounds and payment/variant ambiguity without inference."""

import unittest

from experiments.e3.prepare_easy_142 import FAMILIES, file_contents, retail_candidates, select_retail


class EasyDatasetTests(unittest.TestCase):
    def test_files_are_unique_small_and_conventionally_terminated(self):
        fixtures = [file_contents(142000 + i) for i in range(1, 72)]
        self.assertEqual(len({tuple(f.items()) for f in fixtures}), 71)
        self.assertEqual(file_contents(142001), fixtures[0])
        for fixture in fixtures:
            self.assertEqual(len(fixture), 5)
            for text in fixture.values():
                self.assertTrue(text.isascii() and text.endswith('\n') and not text.endswith('\n\n'))
                self.assertIn(len(text.splitlines()), (1, 2))
                self.assertLess(len(text), 100)

    def test_selection_balances_families_and_never_reuses_an_order(self):
        groups = {family: [{'family': family, 'order_id': f'{family}-{i}', 'new_item_id': str(v)}
                          for i in range(5) for v in range(2)] for family in FAMILIES}
        chosen = select_retail(groups, 7)
        self.assertEqual(len(chosen), len({c['order_id'] for c in chosen}))
        self.assertEqual(sum(c['family'] == FAMILIES[0] for c in chosen), 4)
        self.assertEqual(chosen, select_retail(groups, 7))
        self.assertEqual(len(select_retail(groups, 1)), 1)
        with self.assertRaises(ValueError):
            select_retail(groups, 11)

    def test_ambiguous_targets_and_gift_card_orders_are_excluded(self):
        old = {'item_id': 'old', 'product_id': 'p', 'options': {'color': 'blue'}}
        target = {'item_id': 'new', 'options': {'color': 'red'}, 'available': True}
        db = {'users': {'u': {'email': 'user@example.com', 'payment_methods': {'pay': {'source': 'paypal'}}}},
              'orders': {'o': {'order_id': 'o', 'status': 'pending', 'user_id': 'u', 'items': [old],
                               'payment_history': [{'payment_method_id': 'pay'}]}},
              'products': {'p': {'variants': {'old': {**old, 'available': True}, 'new': target}}}}
        self.assertEqual(len(retail_candidates(db)[FAMILIES[1]]), 1)
        db['products']['p']['variants']['duplicate'] = {**target, 'item_id': 'duplicate'}
        self.assertEqual(retail_candidates(db)[FAMILIES[1]], [])
        del db['products']['p']['variants']['duplicate']
        db['users']['u']['payment_methods']['pay']['source'] = 'gift_card'
        self.assertEqual(retail_candidates(db)[FAMILIES[1]], [])


if __name__ == '__main__':
    unittest.main()
