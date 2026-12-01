import datetime
import unittest
from decimal import Decimal as D
from beancount import loader
from beancount.core.amount import Amount
from beancount.core import getters
from beancount.core import prices
from pytest import approx
from beangrow.config import read_config_from_string
from beangrow.investments import extract, CashFlow
from beangrow.returns import Pricer, compute_irr, truncate_cash_flows


def load(ledger: str, beangrow_cfg: str):
    entries, errors, options_map = loader.load_string(ledger)
    if errors:
        raise ValueError(errors)

    dcontext = options_map["dcontext"]
    accounts = getters.get_accounts(entries)
    price_map = prices.build_price_map(entries)
    pricer = Pricer(price_map)
    beangrow_config = read_config_from_string(beangrow_cfg, [], list(accounts))
    account_data_map = extract(entries, dcontext, beangrow_config, entries[-1].date, False, "")

    return pricer, account_data_map


TEST_CONFIG = """
investments {
  investment {
    currency: "CORP"
    asset_account: "Assets:CORP"
    dividend_accounts: "Income:CORP:Dividend"
    cash_accounts: "Assets:Cash"
  }
}
groups {
  group {
    name: "CORP"
    investment: "Assets:CORP"
  }
}
"""

TEST_LEDGER = """
plugin "beancount.plugins.auto_accounts"
plugin "beancount.plugins.implicit_prices"

2020-01-01 commodity CORP

2020-12-28 * "Buy 1 CORP"
  Assets:CORP                                           1 CORP {101 USD}
  Assets:Cash

2020-12-29 * "Buy 1 CORP"
  Assets:CORP                                           1 CORP {102 USD}
  Assets:Cash

2020-12-30 * "Buy 1 CORP"
  Assets:CORP                                           1 CORP {103 USD}
  Assets:Cash

2020-12-31 * "Buy 1 CORP"
  Assets:CORP                                           1 CORP {104 USD}
  Assets:Cash

2021-01-01 * "Buy 1 CORP"
  Assets:CORP                                           1 CORP {105 USD}
  Assets:Cash
"""


class ReturnsTest(unittest.TestCase):
    def test_truncate_cash_flows(self):
        pricer, account_data_map = load(TEST_LEDGER, TEST_CONFIG)
        account_data = account_data_map["Assets:CORP"]

        cash_flows = truncate_cash_flows(
            pricer, account_data, datetime.date(2020, 12, 30), datetime.date(2021, 1, 1)
        )
        assert cash_flows == [
            # truncate flows before 2020-12-30
            # balance before 2020-12-30: 2 CORP
            # price on 2020-12-30: 103 USD
            CashFlow(
                date=datetime.date(2020, 12, 30),
                amount=Amount(D(-2 * 103), "USD"),
                is_dividend=False,
                source="open",
                account="Assets:CORP",
                transaction=None,
            ),
            CashFlow(
                date=datetime.date(2020, 12, 30),
                amount=Amount(D(-103), "USD"),
                is_dividend=False,
                source="cash",
                account="Assets:CORP",
                transaction=account_data.transactions[2],
            ),
            CashFlow(
                date=datetime.date(2020, 12, 31),
                amount=Amount(D(-104), "USD"),
                is_dividend=False,
                source="cash",
                account="Assets:CORP",
                transaction=account_data.transactions[3],
            ),
            # balance before 2021-01-01: 4 CORP
            # price on 2020-12-31: 104 USD
            CashFlow(
                date=datetime.date(2021, 1, 1),
                amount=Amount(D(4 * 104), "USD"),
                is_dividend=False,
                source="close",
                account="Assets:CORP",
                transaction=None,
            ),
        ]

    def test_compute_irr(self):
        pricer, account_data_map = load(TEST_LEDGER, TEST_CONFIG)
        cash_flows = truncate_cash_flows(
            pricer, account_data_map["Assets:CORP"], datetime.date(2020, 12, 30), datetime.date(2021, 1, 1)
        )

        # 206 USD invested for 2 days + 103 USD invested for 2 days + 104 USD invested for 1 day = 416 USD
        # 206*(1+x)^(2/365) + 103*(1+x)^(2/365) + 104*(1+x)^(1/365) = 416
        irr = compute_irr(cash_flows, pricer, "USD", datetime.date(2021, 1, 1))
        assert irr == approx(3.530, abs=0.001)

    def test_compute_irr_high_return_long_after_last_flow(self):
        # fsolve did not find the IRR for high returns when the end date is
        # long after the last cash flow, and -100% was returned.
        pricer = Pricer(prices.build_price_map([]))
        cash_flows = [
            CashFlow(datetime.date(2020, 1, 1), Amount(D("-100"), "USD"), False, "cash", "Assets:CORP", None),
            CashFlow(datetime.date(2021, 7, 1), Amount(D("1000"), "USD"), False, "cash", "Assets:CORP", None),
        ]

        # 100 USD invested for 547 days = 1000 USD
        # 100*(1+x)^(547/365) = 1000
        expected = 10 ** (365 / 547) - 1
        for end_date in [datetime.date(2021, 7, 2), datetime.date(2023, 12, 31), datetime.date(2026, 12, 31)]:
            irr = compute_irr(cash_flows, pricer, "USD", end_date)
            assert irr == approx(expected, abs=0.001)

      def test_compute_irr_issue_14(self):
        # https://github.com/beancount/beangrow/issues/14
        pricer = Pricer(prices.build_price_map([]))
        cash_flows = [
            CashFlow(datetime.date(2019, 3, 18), Amount(D("-9937.50"), "USD"), False, "cash", "Assets:AAA", None),
            CashFlow(datetime.date(2019, 3, 20), Amount(D("10487.27"), "USD"), False, "cash", "Assets:AAA", None),
        ]
        expected = (10487.27 / 9937.50) ** (365 / 2) - 1
        for end_date in [datetime.date(2019, 3, 21), datetime.date(2019, 12, 31), datetime.date(2021, 9, 19)]:
            assert compute_irr(cash_flows, pricer, "USD", end_date) == approx(expected, rel=1e-6)

    def test_compute_irr_issue_50(self):
        # https://github.com/beancount/beangrow/issues/50
        pricer = Pricer(prices.build_price_map([]))
        value = D("1.21350534") * D("111.517886352539060000")
        cash_flows = [
            CashFlow(datetime.date(2025, 10, 23), Amount(D("-199.98"), "USD"), False, "cash", "Assets:SOL", None),
            CashFlow(datetime.date(2025, 12, 15), Amount(value, "USD"), False, "cash", "Assets:SOL", None),
        ]
        expected = (float(value) / 199.98) ** (365 / 53) - 1
        assert compute_irr(cash_flows, pricer, "USD", datetime.date(2025, 12, 15)) == approx(expected, abs=1e-6)

    def test_compute_irr_issue_51(self):
        # https://github.com/beancount/beangrow/issues/51
        pricer = Pricer(prices.build_price_map([]))
        cash_flows = [
            CashFlow(datetime.date(2020, 5, 20), Amount(D("-72.00"), "USD"), False, "cash", "Assets:ACME", None),
            CashFlow(datetime.date(2020, 11, 1), Amount(D("99.00"), "USD"), False, "cash", "Assets:ACME", None),
        ]
        expected = (99 / 72) ** (365 / 165) - 1
        for days in range(300, 755, 5):
            end_date = datetime.date(2020, 11, 1) + datetime.timedelta(days=days)
            assert compute_irr(cash_flows, pricer, "USD", end_date) == approx(expected, abs=0.0001)