"""The extraction tasks.

Each task builds a ground-truth object from a seed, writes it as a plain-text source document, and asks the model to
extract it again.
"""

from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field


@dataclass(frozen=True)
class Task:
    name: str
    title: str
    output_type: type[BaseModel]
    instructions: str
    build: Callable[[random.Random], tuple[BaseModel, str]]
    scored: Callable[[BaseModel], Any] = lambda output: output.model_dump(mode='json')
    """The part of the output that has a right answer."""


# --- 1. Invoice: nested parties + a long list of line items -------------------------------------


class Party(BaseModel):
    legal_name: str
    street_address: str
    city: str
    postal_code: str
    tax_identifier: str


class LineItem(BaseModel):
    product_description: str
    stock_keeping_unit: str
    quantity_ordered: int
    unit_price: float
    line_total: float


class Invoice(BaseModel):
    invoice_number: str
    issue_date: date
    due_date: date
    currency_code: str = Field(description='ISO 4217')
    vendor: Party
    customer: Party
    line_items: list[LineItem]
    subtotal_amount: float
    total_tax_amount: float
    grand_total_amount: float


_COMPANIES = [
    'Northwind Traders LLC',
    'Contoso Industrial Supply',
    'Fabrikam Components Inc',
    'Tailspin Toys GmbH',
    'Wide World Importers',
    'Proseware Logistics',
    'Litware Office Systems',
    'Adventure Works Cycles',
]
_STREETS = ['Harbor Way', 'Elm Street', 'Industrial Pkwy', 'Mill Road', 'Commerce Dr', 'Lakeview Ave']
_CITIES = [('Seattle', '981'), ('Portland', '972'), ('Denver', '802'), ('Austin', '787'), ('Chicago', '606')]
_PRODUCTS = [
    'Stainless hex bolt M8x40',
    'Nylon lock nut M8',
    'Cordless drill 18V',
    'Safety goggles, anti-fog',
    'Nitrile gloves, box of 100',
    'Cable ties 300mm, pack of 50',
    'LED work light 20W',
    'Measuring tape 8m',
    'Torque wrench 1/2in drive',
    'Silicone sealant, clear',
    'Steel shelving unit 5-tier',
    'Pallet jack 2.5t',
    'Wire stripper, automatic',
    'Ear defenders SNR 30',
    'Hi-vis vest, size L',
    'Extension cord 25m',
    'Hacksaw blades, 10 pack',
    'Sanding discs P120',
    'Workbench vice 6in',
    'Label printer tape 12mm',
    'Duct tape 50m, silver',
    'Spirit level 600mm',
    'Utility knife with blades',
    'Socket set 94 piece',
]


def _party(rng: random.Random, name: str) -> Party:
    city, zip_prefix = rng.choice(_CITIES)
    return Party(
        legal_name=name,
        street_address=f'{rng.randint(10, 9999)} {rng.choice(_STREETS)}',
        city=city,
        postal_code=f'{zip_prefix}{rng.randint(10, 99)}',
        tax_identifier=f'{rng.randint(10, 99)}-{rng.randint(1000000, 9999999)}',
    )


def build_invoice(rng: random.Random) -> tuple[Invoice, str]:
    vendor_name, customer_name = rng.sample(_COMPANIES, 2)
    items = []
    for product in rng.sample(_PRODUCTS, 18):
        quantity = rng.randint(1, 40)
        price = round(rng.uniform(2, 400), 2)
        items.append(
            LineItem(
                product_description=product,
                stock_keeping_unit=f'SKU-{rng.randint(100000, 999999)}',
                quantity_ordered=quantity,
                unit_price=price,
                line_total=round(quantity * price, 2),
            )
        )
    subtotal = round(sum(i.line_total for i in items), 2)
    tax = round(subtotal * 0.0825, 2)
    issued = date(2026, 1, 1) + timedelta(days=rng.randint(0, 200))
    invoice = Invoice(
        invoice_number=f'INV-{rng.randint(10000, 99999)}',
        issue_date=issued,
        due_date=issued + timedelta(days=30),
        currency_code='USD',
        vendor=_party(rng, vendor_name),
        customer=_party(rng, customer_name),
        line_items=items,
        subtotal_amount=subtotal,
        total_tax_amount=tax,
        grand_total_amount=round(subtotal + tax, 2),
    )
    v, c = invoice.vendor, invoice.customer
    rows = '\n'.join(
        f'{i.stock_keeping_unit:<12} {i.product_description:<32} {i.quantity_ordered:>4} x ${i.unit_price:>8.2f} = ${i.line_total:>10.2f}'
        for i in items
    )
    text = f"""INVOICE {invoice.invoice_number}
Issued {issued:%B %d, %Y} - payment due within 30 days ({invoice.due_date:%m/%d/%Y}). All amounts in US dollars.

FROM: {v.legal_name}, {v.street_address}, {v.city} {v.postal_code}. EIN {v.tax_identifier}
BILL TO: {c.legal_name}, {c.street_address}, {c.city} {c.postal_code}. EIN {c.tax_identifier}

{rows}

Subtotal: ${subtotal:.2f}
Sales tax (8.25%): ${tax:.2f}
TOTAL DUE: ${invoice.grand_total_amount:.2f}
"""
    return invoice, text


# --- 2. Medical chronology: list of encounters with nested diagnoses ----------------------------


class Diagnosis(BaseModel):
    icd10_code: str
    diagnosis_description: str


class Encounter(BaseModel):
    encounter_date: date
    provider_name: str
    facility_name: str
    encounter_type: Literal['emergency', 'office_visit', 'imaging', 'physical_therapy', 'surgery']
    chief_complaint: str
    diagnoses: list[Diagnosis]
    treatments_administered: list[str]
    source_page_number: int


class MedicalChronology(BaseModel):
    patient_full_name: str
    date_of_injury: date
    encounters: list[Encounter] = Field(description='In chronological order')


_PROVIDERS = [
    ('Dr. Priya Raman', 'St. Mary Medical Center'),
    ('Dr. James Okafor', 'Westside Orthopedics'),
    ('Dr. Elena Vasquez', 'Lakeshore Imaging'),
    ('Jordan Lee, DPT', 'ProMotion Physical Therapy'),
    ('Dr. Samuel Brandt', 'Northgate Surgical Institute'),
    ('Dr. Mei Tanaka', 'Harbor Family Practice'),
]
_DIAGNOSES = [
    ('S13.4XXA', 'Sprain of ligaments of cervical spine, initial encounter'),
    ('M54.2', 'Cervicalgia'),
    ('S33.5XXA', 'Sprain of ligaments of lumbar spine, initial encounter'),
    ('M54.16', 'Radiculopathy, lumbar region'),
    ('S83.511A', 'Sprain of anterior cruciate ligament of right knee, initial encounter'),
    ('M25.561', 'Pain in right knee'),
    ('G44.309', 'Post-traumatic headache, unspecified, not intractable'),
    ('M51.26', 'Other intervertebral disc displacement, lumbar region'),
]
_TREATMENTS = {
    'emergency': ['IV ketorolac 30mg', 'cervical collar', 'CT head without contrast', 'ice packs'],
    'office_visit': ['cyclobenzaprine 10mg', 'ibuprofen 800mg', 'home exercise program', 'work restrictions'],
    'imaging': ['MRI lumbar spine without contrast', 'MRI right knee', 'X-ray cervical spine 3 views'],
    'physical_therapy': ['therapeutic exercise', 'manual therapy', 'electrical stimulation', 'ultrasound therapy'],
    'surgery': ['arthroscopic ACL reconstruction', 'general anesthesia', 'post-op knee brace'],
}
_COMPLAINTS = {
    'emergency': 'neck pain and headache after rear-end motor vehicle collision',
    'office_visit': 'persistent low back pain radiating to the left leg',
    'imaging': 'evaluation of suspected disc herniation',
    'physical_therapy': 'reduced range of motion and stiffness',
    'surgery': 'right knee instability',
}


def build_chronology(rng: random.Random) -> tuple[MedicalChronology, str]:
    injury = date(2025, 3, 1) + timedelta(days=rng.randint(0, 120))
    kinds = [
        'emergency',
        'office_visit',
        'imaging',
        'office_visit',
        'physical_therapy',
        'physical_therapy',
        'imaging',
        'office_visit',
        'physical_therapy',
        'surgery',
        'office_visit',
        'physical_therapy',
    ]
    encounters = []
    day = injury
    for page, kind in enumerate(kinds, start=1):
        provider, facility = {
            'emergency': _PROVIDERS[0],
            'imaging': _PROVIDERS[2],
            'physical_therapy': _PROVIDERS[3],
            'surgery': _PROVIDERS[4],
        }.get(kind, rng.choice([_PROVIDERS[1], _PROVIDERS[5]]))
        encounters.append(
            Encounter(
                encounter_date=day,
                provider_name=provider,
                facility_name=facility,
                encounter_type=kind,  # type: ignore[arg-type]
                chief_complaint=_COMPLAINTS[kind],
                diagnoses=[
                    Diagnosis(icd10_code=c, diagnosis_description=d)
                    for c, d in rng.sample(_DIAGNOSES, rng.randint(1, 3))
                ],
                treatments_administered=rng.sample(_TREATMENTS[kind], rng.randint(1, min(3, len(_TREATMENTS[kind])))),
                source_page_number=page * 2 + rng.randint(0, 1),
            )
        )
        day += timedelta(days=rng.randint(3, 21))
    chronology = MedicalChronology(patient_full_name='Maria Delgado', date_of_injury=injury, encounters=encounters)
    pages = []
    for e in encounters:
        dx = '; '.join(f'{d.diagnosis_description} ({d.icd10_code})' for d in e.diagnoses)
        pages.append(
            f"""--- Page {e.source_page_number} ---
{e.facility_name.upper()} | {e.encounter_type.replace('_', ' ').title()} note
Date of service: {e.encounter_date:%m/%d/%Y}    Provider: {e.provider_name}
Patient: Delgado, Maria. Presents with {e.chief_complaint}.
Assessment: {dx}.
Plan / treatment rendered: {', '.join(e.treatments_administered)}."""
        )
    text = f'Records for Maria Delgado, injured in a motor vehicle collision on {injury:%B %d, %Y}.\n\n' + '\n\n'.join(
        pages
    )
    return chronology, text


# --- 3. Org chart: a recursive schema ------------------------------------------------------------


class Department(BaseModel):
    department_name: str
    department_head: str
    headcount: int
    sub_departments: list[Department]


class OrgChart(BaseModel):
    company_name: str
    root_department: Department


_DEPARTMENTS = {
    'Engineering': ['Platform', 'Product Engineering', 'Data', 'Security'],
    'Platform': ['Infrastructure', 'Developer Experience'],
    'Product Engineering': ['Web', 'Mobile', 'Payments'],
    'Data': ['Analytics', 'Machine Learning'],
    'Go To Market': ['Sales', 'Marketing', 'Customer Success'],
    'Sales': ['Enterprise Sales', 'Mid-Market Sales'],
    'Operations': ['Finance', 'People', 'Legal'],
}
_FIRST = [
    'Avery',
    'Blake',
    'Casey',
    'Devon',
    'Emerson',
    'Finley',
    'Harper',
    'Jules',
    'Kai',
    'Logan',
    'Morgan',
    'Noel',
    'Parker',
    'Quinn',
    'Reese',
    'Rowan',
    'Sage',
    'Taylor',
    'Wren',
    'Skyler',
]
_LAST = ['Nguyen', 'Patel', 'Garcia', 'Kim', 'Okafor', 'Rossi', 'Schmidt', 'Haddad', 'Silva', 'Novak']


def build_org(rng: random.Random) -> tuple[OrgChart, str]:
    def dept(name: str) -> Department:
        children = [dept(child) for child in _DEPARTMENTS.get(name, [])]
        own = rng.randint(2, 12)
        return Department(
            department_name=name,
            department_head=f'{rng.choice(_FIRST)} {rng.choice(_LAST)}',
            headcount=own + sum(c.headcount for c in children),
            sub_departments=children,
        )

    root = Department(
        department_name='Executive Office',
        department_head='Alexis Moreau',
        headcount=0,
        sub_departments=[dept('Engineering'), dept('Go To Market'), dept('Operations')],
    )
    root.headcount = 3 + sum(c.headcount for c in root.sub_departments)
    org = OrgChart(company_name='Brightline Robotics', root_department=root)

    def render(d: Department, depth: int) -> list[str]:
        line = f'{"  " * depth}- {d.department_name} (led by {d.department_head}; {d.headcount} people in total)'
        return [line] + [row for c in d.sub_departments for row in render(c, depth + 1)]

    text = 'Brightline Robotics org chart (headcounts include everyone below):\n' + '\n'.join(render(root, 0))
    return org, text


# --- 4. Product catalog: a discriminated union in a list -----------------------------------------


class Book(BaseModel):
    product_type: Literal['book']
    title: str
    author_name: str
    page_count: int
    isbn_number: str
    retail_price: float


class Laptop(BaseModel):
    product_type: Literal['laptop']
    model_name: str
    manufacturer_name: str
    memory_gigabytes: int
    storage_gigabytes: int
    retail_price: float


class Apparel(BaseModel):
    product_type: Literal['apparel']
    item_name: str
    brand_name: str
    available_sizes: list[str]
    primary_color: str
    retail_price: float


class Catalog(BaseModel):
    store_name: str
    products: list[Annotated[Book | Laptop | Apparel, Field(discriminator='product_type')]]


_BOOKS = [
    ('The Quiet Orbit', 'Lena Marsh'),
    ('Salt and Circuitry', 'Omar Haddad'),
    ('A Field Guide to Fog', 'Iris Bell'),
    ('Ledger of Small Things', 'Tomas Reyes'),
    ('North of Nowhere', 'Ada Quinn'),
    ('The Glass Orchard', 'Noor Siddiqui'),
    ('Paper Lanterns', 'Felix Ward'),
    ('Night Shift Atlas', 'June Okoro'),
]
_LAPTOPS = [
    ('Aero 14', 'Lumen'),
    ('Forge Pro 16', 'Corvid'),
    ('Slate Air 13', 'Northpeak'),
    ('Titan X17', 'Corvid'),
    ('Breeze 15', 'Lumen'),
    ('Quill 14 Studio', 'Northpeak'),
    ('Vector 16', 'Ardent'),
    ('Pixel Slab 12', 'Ardent'),
]
_APPAREL = [
    ('Trail Fleece Jacket', 'Ridgeway'),
    ('Merino Crew Sweater', 'Fjell'),
    ('Rain Shell Parka', 'Ridgeway'),
    ('Linen Button-Down', 'Coastline'),
    ('Canvas Work Pants', 'Ironbark'),
    ('Packable Down Vest', 'Fjell'),
    ('Organic Cotton Tee', 'Coastline'),
    ('Wool Beanie', 'Ironbark'),
]
_COLORS = ['forest green', 'charcoal', 'navy', 'rust', 'oatmeal', 'black']


def build_catalog(rng: random.Random) -> tuple[Catalog, str]:
    products: list[Book | Laptop | Apparel] = []
    lines = []
    for title, author in _BOOKS:
        b = Book(
            product_type='book',
            title=title,
            author_name=author,
            page_count=rng.randint(180, 720),
            isbn_number=f'978-{rng.randint(0, 9)}-{rng.randint(100, 999)}-{rng.randint(10000, 99999)}-{rng.randint(0, 9)}',
            retail_price=round(rng.uniform(9, 40), 2),
        )
        products.append(b)
        lines.append(
            f'"{b.title}" by {b.author_name}, {b.page_count} pages, ISBN {b.isbn_number}, ${b.retail_price:.2f}.'
        )
    for model, maker in _LAPTOPS:
        lp = Laptop(
            product_type='laptop',
            model_name=model,
            manufacturer_name=maker,
            memory_gigabytes=rng.choice([8, 16, 32, 64]),
            storage_gigabytes=rng.choice([256, 512, 1024, 2048]),
            retail_price=round(rng.uniform(600, 3200), 2),
        )
        products.append(lp)
        lines.append(
            f'{lp.manufacturer_name} {lp.model_name} laptop with {lp.memory_gigabytes}GB RAM and a {lp.storage_gigabytes}GB SSD: ${lp.retail_price:.2f}.'
        )
    for item, brand in _APPAREL:
        sizes = sorted(
            rng.sample(['XS', 'S', 'M', 'L', 'XL', 'XXL'], rng.randint(2, 5)),
            key=['XS', 'S', 'M', 'L', 'XL', 'XXL'].index,
        )
        a = Apparel(
            product_type='apparel',
            item_name=item,
            brand_name=brand,
            available_sizes=sizes,
            primary_color=rng.choice(_COLORS),
            retail_price=round(rng.uniform(15, 260), 2),
        )
        products.append(a)
        lines.append(
            f'{a.brand_name} {a.item_name} in {a.primary_color}, sizes {", ".join(a.available_sizes)}, ${a.retail_price:.2f}.'
        )
    order = list(range(len(products)))
    rng.shuffle(order)
    catalog = Catalog(store_name='Wayfarer General Store', products=[products[i] for i in order])
    text = 'Wayfarer General Store - spring inventory, in shelf order:\n' + '\n'.join(
        f'{n}. {lines[i]}' for n, i in enumerate(order, 1)
    )
    return catalog, text


# --- 5. Bank statement: a long list of small objects --------------------------------------------


class Transaction(BaseModel):
    posting_date: date
    merchant_name: str
    amount_usd: float = Field(description='Negative for debits')
    spending_category: Literal['groceries', 'dining', 'transport', 'utilities', 'subscriptions', 'income', 'shopping']
    is_recurring_charge: bool


class BankStatement(BaseModel):
    account_holder_name: str
    statement_period_start: date
    statement_period_end: date
    opening_balance_usd: float
    closing_balance_usd: float
    transactions: list[Transaction]


_MERCHANTS = [
    ('Trader Joes', 'groceries', False),
    ('Safeway', 'groceries', False),
    ('Blue Bottle', 'dining', False),
    ('Chipotle', 'dining', False),
    ('Uber', 'transport', False),
    ('Clipper Card', 'transport', False),
    ('PG&E', 'utilities', True),
    ('Comcast', 'utilities', True),
    ('Netflix', 'subscriptions', True),
    ('Spotify', 'subscriptions', True),
    ('Amazon', 'shopping', False),
    ('REI', 'shopping', False),
]


def build_statement(rng: random.Random) -> tuple[BankStatement, str]:
    start = date(2026, 5, 1)
    rows = []
    for _ in range(36):
        merchant, category, recurring = rng.choice(_MERCHANTS)
        rows.append(
            Transaction(
                posting_date=start + timedelta(days=rng.randint(0, 30)),
                merchant_name=merchant,
                amount_usd=-round(rng.uniform(4, 180), 2),
                spending_category=category,  # type: ignore[arg-type]
                is_recurring_charge=recurring,
            )
        )
    for day in (0, 14):
        rows.append(
            Transaction(
                posting_date=start + timedelta(days=day),
                merchant_name='Acme Payroll',
                amount_usd=3150.0,
                spending_category='income',
                is_recurring_charge=True,
            )
        )
    rows.sort(key=lambda t: t.posting_date)
    opening = round(rng.uniform(1000, 5000), 2)
    closing = round(opening + sum(t.amount_usd for t in rows), 2)
    statement = BankStatement(
        account_holder_name='Jordan Avery',
        statement_period_start=start,
        statement_period_end=date(2026, 5, 31),
        opening_balance_usd=opening,
        closing_balance_usd=closing,
        transactions=rows,
    )
    lines = '\n'.join(
        f'{t.posting_date:%m/%d}  {t.merchant_name:<14} {t.amount_usd:>9.2f}  [{t.spending_category}{", recurring" if t.is_recurring_charge else ""}]'
        for t in rows
    )
    text = (
        f'Checking account statement for Jordan Avery, May 1-31, 2026.\n'
        f'Opening balance ${opening:.2f}. Closing balance ${closing:.2f}.\n\n{lines}\n'
    )
    return statement, text


# --- 6. Word problems: the model reasons in the output, in `step_by_step_reasoning` -------------


class Solution(BaseModel):
    problem_number: int
    step_by_step_reasoning: str = Field(description='Work through the problem before giving the answer')
    final_answer: float = Field(description='A number only, rounded to 2 decimal places')


class Solutions(BaseModel):
    solutions: list[Solution]


def _word_problem(rng: random.Random) -> tuple[str, float]:
    kind = rng.randrange(6)
    if kind == 0:
        crates, per, damaged, box = rng.randint(12, 60), rng.randint(8, 40), rng.randint(5, 90), rng.randint(6, 24)
        return (
            f'A warehouse receives {crates} crates with {per} units in each. {damaged} units are damaged and thrown '
            f'away. The rest are packed into boxes of {box}. How many full boxes are there?',
            (crates * per - damaged) // box,
        )
    if kind == 1:
        rate, regular, worked = rng.randint(14, 40), rng.randint(30, 40), rng.randint(42, 58)
        return (
            f'Mia earns ${rate} an hour for her first {regular} hours in a week and 1.5 times that for every hour '
            f'after. She works {worked} hours. How many dollars does she earn?',
            rate * regular + 1.5 * rate * (worked - regular),
        )
    if kind == 2:
        v1, t1, v2, t2 = rng.randint(40, 90), rng.randint(2, 5), rng.randint(60, 130), rng.randint(1, 4)
        return (
            f'A train travels at {v1} km/h for {t1} hours, then at {v2} km/h for {t2} hours. '
            f'What is its average speed over the whole trip, in km/h?',
            (v1 * t1 + v2 * t2) / (t1 + t2),
        )
    if kind == 3:
        price, off, tax = rng.randint(20, 240), rng.choice([10, 15, 20, 25, 30, 40]), rng.choice([5, 6, 8, 10])
        return (
            f'A jacket costs ${price}. It is discounted by {off}%, and then {tax}% sales tax is added to the '
            f'discounted price. What is the final price in dollars?',
            price * (1 - off / 100) * (1 + tax / 100),
        )
    if kind == 4:
        fill, drain = rng.randint(9, 30), rng.randint(2, 8)
        minutes, start = rng.randint(12, 80), rng.randint(20, 300)
        return (
            f'A tank holds {start + (fill - drain) * minutes} liters and currently contains {start} liters. Water '
            f'flows in at {fill} liters per minute while {drain} liters per minute drain out. '
            f'How many minutes until the tank is full?',
            minutes,
        )
    students, share, per_bus = rng.randint(120, 480), rng.choice([20, 25, 40, 50, 60, 75]), rng.randint(18, 52)
    going = students * share // 100
    return (
        f'A school has {students} students and {share}% of them, rounded down to a whole student, are going on a trip. '
        f'Each bus seats {per_bus} students. How many buses are needed?',
        -(-going // per_bus),
    )


def build_word_problems(rng: random.Random) -> tuple[Solutions, str]:
    problems = [_word_problem(rng) for _ in range(10)]
    expected = Solutions(
        solutions=[
            Solution(problem_number=n, step_by_step_reasoning='', final_answer=round(answer, 2))
            for n, (_, answer) in enumerate(problems, 1)
        ]
    )
    return expected, '\n\n'.join(f'Problem {n}. {text}' for n, (text, _) in enumerate(problems, 1))


TASKS = [
    Task(
        'invoice',
        'Invoice · 18 line items',
        Invoice,
        'Extract the invoice. Include every line item, in order.',
        build_invoice,
    ),
    Task(
        'chronology',
        'Medical chronology · 12 encounters',
        MedicalChronology,
        'Build a medical chronology from these records. Include every encounter.',
        build_chronology,
    ),
    Task(
        'org_chart',
        'Org chart · recursive, 23 departments',
        OrgChart,
        'Extract the full org chart, preserving the hierarchy exactly.',
        build_org,
    ),
    Task(
        'catalog',
        'Catalog · union of 3 product types × 24',
        Catalog,
        'Extract every product in shelf order, using the right product type for each.',
        build_catalog,
    ),
    Task(
        'statement',
        'Bank statement · 38 transactions',
        BankStatement,
        'Extract the statement and every transaction, in order.',
        build_statement,
    ),
    Task(
        'word_problems',
        'Word problems · 10 multi-step, reasoning',
        Solutions,
        'Solve every problem, in order.',
        build_word_problems,
        scored=lambda output: [(s.problem_number, s.final_answer) for s in output.solutions],  # type: ignore[attr-defined]
    ),
]


# --- Scoring -------------------------------------------------------------------------------------


def leaves(value: Any, path: str = '') -> dict[str, Any]:
    """JSON data as `{path: leaf value}`, with the length of every list."""
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for k, v in value.items():
            out.update(leaves(v, f'{path}.{k}' if path else k))
        return out
    if isinstance(value, list):
        out = {f'{path}#len': len(value)}
        for i, v in enumerate(value):
            out.update(leaves(v, f'{path}[{i}]'))
        return out
    return {path: value}


def _same(a: Any, b: Any) -> bool:
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        return abs(float(a) - float(b)) < 0.005
    if isinstance(a, str) and isinstance(b, str):
        return ' '.join(a.casefold().split()) == ' '.join(b.casefold().split())
    return a == b


def accuracy(task: Task, expected: BaseModel, actual: BaseModel | None) -> float:
    """The share of ground-truth leaf values matched exactly."""
    if actual is None:
        return 0.0
    want = leaves(task.scored(expected))
    got = leaves(task.scored(actual))
    return sum(_same(v, got.get(k)) for k, v in want.items()) / len(want)
