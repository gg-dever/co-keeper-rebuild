"""Seeded generator for a synthetic small-business ledger.

The business (a fictional paddling outfitter), its chart of accounts, vendors and amounts are all
invented. Nothing here is copied from, or fitted to, a real ledger. The knobs in `Config` are design
choices, so scores on this data describe the pipeline on *this* simulation, not on real books.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_PATH = Path("data/synthetic_ledger.csv")


@dataclass(frozen=True)
class Config:
    seed: int = 20261225
    first_year: int = 2021
    last_year: int = 2025
    volume: float = 0.65  # scales the expected row counts listed in ACCOUNTS
    yearly_growth: float = 0.08
    vendor_churn: float = 0.20  # share of regular vendors replaced each January
    vendor_recode: float = 0.05  # share of regular vendors moved to a sibling account each January
    label_noise: float = 0.025  # bookkeeper mistakes: row coded to a sibling account
    general_store_share: float = 0.20  # rows in eligible accounts bought at a multi-purpose store
    refund_share: float = 0.02
    descriptive_name_share: float = 0.5  # vendors whose name hints at what they sell
    p_vendor_blank: float = 0.20
    p_vendor_messy: float = 0.15
    p_memo_bank: float = 0.45
    p_memo_note: float = 0.35  # the rest of the memos are blank or say nothing useful


@dataclass
class Account:
    code: int
    name: str
    rows: int  # expected rows in the first year, before Config.volume (ignored when monthly)
    vendors: int  # regular vendors active at any time
    oneoff: float  # share of rows from vendors never seen again
    amount: float  # median
    sigma: float
    hints: str
    notes: str
    siblings: tuple[int, ...] = ()
    income: bool = False
    monthly: bool = False
    general: bool = False
    start: int = 0
    end: int = 9999

    @property
    def label(self) -> str:
        return f"{self.code} {self.name}"


# fmt: off
ACCOUNTS = [
    Account(4010, "Guided Trip Revenue", 210, 14, .45, 420, .7, "School|Club|Retreats|Social Group", "half day paddle|group trip deposit|river tour balance|guided tour", (4020, 4040), income=True),
    Account(4020, "Gear Rental Revenue", 160, 10, .45, 95, .6, "Club|Campground|Lodge|Holidays", "kayak hire|board rental 2 days|canoe hire weekend|late return", (4010,), income=True),
    Account(4030, "Shop Counter Takings", 120, 3, .05, 310, .5, "Payouts|Settlement|Terminal", "daily takings|card batch|till banking", (4010, 4020), income=True),
    Account(4040, "Paddle Class Fees", 60, 6, .50, 140, .4, "School|Academy|Youth Club", "beginner class|rescue course seat|skills clinic", (4010,), income=True, start=2024),
    Account(5010, "Goods Bought for Resale", 75, 9, .15, 640, .8, "Wholesale|Outdoor Supply|Apparel|Trading", "stock order|spring range|restock dry bags", (6610, 5050), general=True),
    Account(5020, "Freelance Guide Pay", 95, 8, .10, 260, .4, "Guiding|Adventures", "guide day rate|lead guide sat|assistant guide 2 days", (6710,)),
    Account(5030, "River Access Fees", 28, 4, .15, 85, .7, "Parks|River Trust|Forestry", "launch permit|access fee|day use pass", (6820, 6130)),
    Account(5040, "Trip Provisions", 85, 8, .30, 62, .6, "Bakery|Grocers|Farm Shop|Deli", "packed lunches|trip snacks|group lunch order", (6720,), general=True),
    Account(5050, "Rental Fleet Upkeep", 48, 6, .25, 130, .9, "Marine|Boatworks|Composites", "paddle blades|hull repair kit|replacement hatch", (6630, 5010), general=True),
    Account(5060, "Fleet Safety Inspections", 26, 3, .20, 180, .4, "Inspection|Safety Testing", "annual buoyancy test|vest inspection|hull check", (5050,), start=2025),
    Account(6010, "Shopfront Lease", 0, 1, 0, 2350, .02, "Property|Estates", "rent|unit 3 lease", (6020,), monthly=True),
    Account(6020, "Boat Shed Lease", 0, 1, 0, 780, .02, "Storage|Yards", "shed rent|yard space", (6010,), monthly=True),
    Account(6030, "Power and Water", 0, 3, 0, 165, .35, "Energy|Water|Electric", "meter reading|usage period|quarterly water", (6040,), monthly=True),
    Account(6040, "Broadband and Mobiles", 0, 2, 0, 88, .10, "Telecom|Fibre|Mobile", "line rental|data plan", (6030,), monthly=True),
    Account(6050, "Software (All Tools)", 0, 7, 0, 46, .60, "Cloud|Soft|Apps|Labs", "seat licence|pro plan|monthly plan", (6040,), monthly=True, end=2022),
    Account(6051, "Reservation System Costs", 0, 3, 0, 84, .40, "Bookings|Reserve|Scheduler", "booking plan|reservations module", (6052, 6510), monthly=True, start=2023),
    Account(6052, "Back Office Software", 0, 5, 0, 38, .60, "Cloud|Soft|Apps|Labs", "seat licence|pro plan|monthly plan", (6051, 6040), monthly=True, start=2023),
    Account(6110, "Van Fuel", 140, 7, .25, 58, .35, "Fuel|Service Station|Garage", "diesel|fill up|van 2 fuel", (6120, 6130)),
    Account(6120, "Van Servicing", 20, 4, .30, 290, .8, "Motors|Garage|Tyres", "oil change|brake pads|tyre swap", (6110,)),
    Account(6130, "Parking and Road Tolls", 55, 5, .35, 9, .6, "Parking|Tollway|Car Park", "parking|toll|trailhead parking", (6110, 5030)),
    Account(6210, "Liability Cover", 0, 1, 0, 415, .05, "Underwriters|Mutual", "policy instalment|public liability", (6220,), monthly=True),
    Account(6220, "Van Cover", 0, 1, 0, 172, .05, "Insurance|Mutual", "policy instalment|fleet policy", (6210,), monthly=True),
    Account(6310, "Paid Online Promotion", 70, 4, .10, 75, .8, "Ads|Media|Digital", "campaign spend|ad credit|boosted post", (6320,)),
    Account(6320, "Print and Fairs", 24, 4, .40, 210, .8, "Print|Signs|Events", "flyers|stall fee|banner reprint", (6310,)),
    Account(6410, "Bookkeeping and Tax Help", 16, 2, .15, 380, .5, "Accounting|Tax|Ledgers", "quarterly return|payroll run|year end", (6420,)),
    Account(6420, "Legal Advice", 6, 2, .30, 520, .7, "Law|Legal", "waiver review|contract review", (6410,)),
    Account(6510, "Card Processing Costs", 105, 3, .02, 24, .9, "Payments|Merchant Services|Pay", "processing fee|terminal rental|gateway fee", (6520,)),
    Account(6520, "Bank Charges", 30, 2, .02, 14, .5, "Bank|Credit Union", "service charge|outgoing transfer charge|account fee", (6510,)),
    Account(6610, "Shop Consumables", 70, 7, .25, 41, .7, "Supply|Paper|Packaging", "till rolls|bags and tape|label printer refills", (6630, 6620), general=True),
    Account(6620, "Cleaning and Laundry", 32, 3, .20, 52, .5, "Cleaning|Laundry|Janitorial", "wetsuit wash|floor cleaner|towels", (6610,), general=True),
    Account(6630, "Small Tools", 34, 4, .30, 47, .8, "Tools|Hardware", "drill bits|strap ratchets|socket set", (5050, 6610), general=True),
    Account(6710, "Staff Certifications", 14, 3, .35, 175, .5, "Training|First Aid|Institute", "first aid renewal|instructor cert", (5020,)),
    Account(6720, "Crew Meals", 65, 8, .45, 34, .6, "Cafe|Diner|Pizza|Kitchen", "crew lunch|season kickoff dinner|coffee run", (5040,), general=True),
    Account(6730, "Overnight Stays", 14, 3, .60, 145, .5, "Inn|Hotel|Lodge", "2 nights|trade fair stay", (6740,)),
    Account(6740, "Fares and Rides", 22, 4, .40, 38, .9, "Rail|Taxi|Air", "train to fair|airport ride", (6730, 6130)),
    Account(6810, "Postage and Couriers", 36, 4, .15, 17, .6, "Courier|Parcel|Post", "parcel return|label|gear shipment", (6610,)),
    Account(6820, "Licences and Filings", 9, 3, .30, 110, .7, "County Office|Registry", "annual filing|trailer registration", (5030,)),
    Account(6990, "Unsorted Spending", 18, 3, .60, 55, 1.1, "Trading|Services", "ask owner|no receipt", (6610, 6630)),
]
# fmt: on

_STARTS = (
    "Brack Tarn Quill Velm Osk Hask Pell Dray Zorn Fenl Gris Junv Kestr Lorv Mabr Nyss Orr Prav "
    "Rusk Sorr Thav Ulm Vard Wrex Yarr Zell Birn Crov Dulv Eskr Ambl Blev Clun Drost Eld Frask "
    "Gwen Holv Ildr Jask Krenn Lund Mirv Nold Ovr Plim Quor Rilk Stoh Trem Ubb Vint Wolm Yelv"
).split()
_ENDS = (
    "amoor ova iden imere ewick athe ona usk elby arrow ingle ora esque atten olm ivar "
    "agor eth illo umber osti andry ekka orund ifane ulter ospe achen ibby ombe"
).split()
_CITIES = "TARNFORD|EASTMERE|QUILLHAVEN|PELLBRIDGE|ORRSBY|VARDON FALLS|GRISWOLD BAY".split("|")
_STATES = "OR WA ID MT".split()
_PREFIXES = ("POS PURCHASE ", "ACH DEBIT ", "SQ *", "TST* ", "CHECKCARD {d4} ", "RECURRING ", "")
_VAGUE = ("", "", "", "inv {d4}", "invoice", "see receipt", "monthly", "order {d4}", "ref {d5}")
_LEGAL = (" LLC", " Inc", " Ltd", " Co")


@dataclass
class Vendor:
    vendor_id: str
    name: str
    base: float = 1.0
    day: int = 1
    accounts: list[int] = field(default_factory=list)


class LedgerGenerator:
    def __init__(self, config: Config | None = None):
        self.cfg = config or Config()
        self.rng = np.random.default_rng(self.cfg.seed)
        self.accounts = {a.code: a for a in ACCOUNTS}
        self._names: set[str] = set()
        self._n_vendors = 0

    def _pick(self, options):
        return options[int(self.rng.integers(len(options)))]

    def _fill(self, template: str) -> str:
        d4, d5 = self.rng.integers(1000, 9999), self.rng.integers(10000, 99999)
        return template.format(d4=d4, d5=d5)

    def _new_vendor(self, hints: str | None) -> Vendor:
        while True:
            name = self._pick(_STARTS) + self._pick(_ENDS)
            if hints and self.rng.random() < self.cfg.descriptive_name_share:
                name += " " + self._pick(hints.split("|"))
            elif self.rng.random() < 0.6:
                name += " & " + self._pick(_STARTS) + self._pick(_ENDS)
            if name not in self._names:
                break
        self._names.add(name)
        self._n_vendors += 1
        return Vendor(
            f"V{self._n_vendors:05d}",
            name,
            base=float(np.exp(self.rng.normal(0, 0.35))),
            day=int(self.rng.integers(1, 28)),
        )

    def _typo(self, text: str) -> str:
        i = int(self.rng.integers(1, len(text) - 1))
        return text[:i] + text[i + 1 :]

    def _vendor_text(self, vendor: Vendor) -> str:
        r = self.rng.random()
        if r < self.cfg.p_vendor_blank:
            return ""
        if r < self.cfg.p_vendor_blank + self.cfg.p_vendor_messy:
            style = int(self.rng.integers(4))
            return [
                vendor.name.upper(),
                vendor.name + self._pick(_LEGAL),
                self._typo(vendor.name),
                f"{vendor.name} #{self.rng.integers(100, 999)}",
            ][style]
        return vendor.name

    def _bank_string(self, vendor: Vendor) -> str:
        name = vendor.name.upper()
        if self.rng.random() < 0.35:
            name = name[: int(self.rng.integers(10, 18))].strip()
        out = self._fill(self._pick(_PREFIXES)) + name
        if self.rng.random() < 0.4:
            out += f" #{self.rng.integers(100, 9999)}"
        if self.rng.random() < 0.5:
            out += f" {self._pick(_CITIES)} {self._pick(_STATES)}"
        return out

    def _memo(self, vendor: Vendor, account: Account, vendor_text: str) -> str:
        r = self.rng.random()
        if r < self.cfg.p_memo_bank or not vendor_text:  # a row always identifies itself somehow
            return self._bank_string(vendor)
        if r < self.cfg.p_memo_bank + self.cfg.p_memo_note:
            return self._pick(account.notes.split("|"))
        return self._fill(self._pick(_VAGUE))

    def _row(self, date, vendor: Vendor, account: Account) -> dict:
        amount = account.amount * vendor.base * np.exp(self.rng.normal(0, account.sigma))
        sign = 1 if account.income else -1
        vendor_text = self._vendor_text(vendor)
        memo = self._memo(vendor, account, vendor_text)
        if not account.monthly and self.rng.random() < self.cfg.refund_share:
            sign, memo = -sign, f"REFUND {memo}".strip()
        label = account
        if self.rng.random() < self.cfg.label_noise:
            live = [self.accounts[c] for c in account.siblings if self._live(c, date.year)]
            label = self._pick(live) if live else account
        return {
            "date": date,
            "vendor_id": vendor.vendor_id,
            "vendor_name": vendor_text,
            "memo": memo,
            "amount": round(float(sign * max(amount, 0.5)), 2),
            "account": label.label,
        }

    def _live(self, code: int, year: int) -> bool:
        return self.accounts[code].start <= year <= self.accounts[code].end

    def _roll_vendors(self, pools: dict[int, list[Vendor]], year: int) -> None:
        """Start-of-year changes: account openings/closures, vendor churn, vendor recoding."""
        if 6050 in pools and not self._live(6050, year):  # software account is split in two
            for i, vendor in enumerate(pools.pop(6050)):
                pools.setdefault(6051 if i % 3 == 0 else 6052, []).append(vendor)
        moves = []
        for code, pool in pools.items():
            account = self.accounts[code]
            for i, vendor in enumerate(pool):
                r = self.rng.random()
                if r < self.cfg.vendor_churn:
                    pool[i] = self._new_vendor(account.hints)
                elif r < self.cfg.vendor_churn + self.cfg.vendor_recode:
                    targets = [c for c in account.siblings if self._live(c, year)]
                    if targets and len(pool) > 1:
                        moves.append((code, self._pick(targets), vendor))
        for source, target, vendor in moves:
            if len(pools[source]) > 1:
                pools[source].remove(vendor)
                pools.setdefault(target, []).append(vendor)
        for code, account in self.accounts.items():
            if self._live(code, year):
                pool = pools.setdefault(code, [])
                while len(pool) < account.vendors:
                    pool.append(self._new_vendor(account.hints))

    def generate(self) -> pd.DataFrame:
        cfg, rng = self.cfg, self.rng
        pools: dict[int, list[Vendor]] = {}
        general = [self._new_vendor(None) for _ in range(6)]
        rows = []
        for year in range(cfg.first_year, cfg.last_year + 1):
            self._roll_vendors(pools, year)
            growth = (1 + cfg.yearly_growth) ** (year - cfg.first_year)
            start = pd.Timestamp(year, 1, 1)
            n_days = 366 if start.is_leap_year else 365
            for code, account in self.accounts.items():
                if not self._live(code, year):
                    continue
                pool = pools[code]
                if account.monthly:
                    for vendor in pool:
                        rows += [
                            self._row(pd.Timestamp(year, m, vendor.day), vendor, account)
                            for m in range(1, 13)
                        ]
                    continue
                weights = 1 / np.arange(1, len(pool) + 1)
                weights /= weights.sum()
                for _ in range(rng.poisson(account.rows * cfg.volume * growth)):
                    if account.general and rng.random() < cfg.general_store_share:
                        vendor = self._pick(general)
                    elif rng.random() < account.oneoff:
                        vendor = self._new_vendor(account.hints)
                    else:
                        vendor = pool[int(rng.choice(len(pool), p=weights))]
                    # paddling is seasonal: activity peaks mid-year
                    day = int(rng.normal(190, 85)) % n_days
                    rows.append(self._row(start + pd.Timedelta(days=day), vendor, account))
        df = pd.DataFrame(rows).sort_values("date", kind="stable").reset_index(drop=True)
        df.insert(0, "txn_id", [f"T{i:06d}" for i in range(1, len(df) + 1)])
        return df


def load_ledger(path: Path | str = DEFAULT_PATH) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["date"], dtype={"vendor_name": str, "memo": str})
    return df.fillna({"vendor_name": "", "memo": ""})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_PATH)
    args = parser.parse_args()
    df = LedgerGenerator().generate()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False, date_format="%Y-%m-%d", lineterminator="\n")
    print(f"{len(df)} rows, {df.account.nunique()} accounts -> {args.out}")


if __name__ == "__main__":
    main()
