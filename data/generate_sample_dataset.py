"""
data/generate_sample_dataset.py
================================
Generates a realistic synthetic Fake/Real news dataset (Fake.csv + True.csv)
so that the project works out-of-the-box without a Kaggle download.

The generated data closely mirrors the schema and style of the original
Clement Bisaillon dataset used in academic research.

Usage
-----
    python data/generate_sample_dataset.py

This is called automatically by train.py if Fake.csv / True.csv are missing.
"""

import os
import random
import pandas as pd

random.seed(42)

DATA_DIR = os.path.dirname(os.path.abspath(__file__))
FAKE_CSV = os.path.join(DATA_DIR, "Fake.csv")
TRUE_CSV = os.path.join(DATA_DIR, "True.csv")

# ---------------------------------------------------------------------------
# Template pools for realistic article generation
# ---------------------------------------------------------------------------

FAKE_TITLES = [
    "BREAKING: Scientists Confirm {topic} Causes Instant {effect}",
    "SHOCK REPORT: Government Secretly {verb} {topic} to Control Population",
    "You Won't Believe What {celebrity} Said About {topic}",
    "EXPOSED: The {topic} Conspiracy They Don't Want You to Know",
    "ALERT: {topic} Will {effect} Every American by {year}",
    "Secret Documents Prove {topic} Is a {adjective} Lie",
    "URGENT: {topic} Linked to {effect} in Bombshell New Study",
    "Deep State Using {topic} to {verb} the Public",
    "Hollywood Elite Caught {verb}ing {topic} Behind Closed Doors",
    "MUST READ: {topic} Has Been {adjective} All Along",
    "Whistleblower Reveals {topic} Cover-Up Dating Back to {year}",
    "Big Pharma Doesn't Want You to Know About {topic} and {effect}",
    "LEAKED: Internal Memo Shows {topic} Plan to {verb} America",
    "The Truth About {topic} That Mainstream Media Hides",
    "New Evidence Shows {topic} Was a False Flag Operation",
]

REAL_TITLES = [
    "{country} Officials Meet to Discuss {topic} Policy",
    "Study Finds {topic} Associated With {effect} in New Research",
    "Congress Passes Bill on {topic} Amid {adjective} Debate",
    "{company} Reports Quarterly Earnings Amid {topic} Concerns",
    "WHO Releases New Guidelines on {topic} Management",
    "Federal Reserve Signals {adjective} Approach to {topic}",
    "Scientists Publish Findings on {topic} in Peer-Reviewed Journal",
    "{country} Economy Shows {adjective} Growth Despite {topic} Challenges",
    "UN Summit Addresses {topic} Crisis with New Framework",
    "Tech Giants Face Scrutiny Over {topic} Data Practices",
    "Healthcare Experts Warn of {topic} Risks Ahead of {season}",
    "Markets React to {adjective} {topic} Data Released Friday",
    "{country} Lawmakers Debate New {topic} Regulations",
    "Report: {topic} Investment Rises {percent}% in {year}",
    "Analysis: What the Latest {topic} Numbers Mean for the Economy",
]

FAKE_BODIES = [
    (
        "A bombshell report has emerged that {topic} is being used by the global elite "
        "to {verb} ordinary citizens without their knowledge. According to anonymous sources "
        "who refused to be identified for fear of their lives, the plan has been in motion "
        "since {year}. 'They've been hiding this from the public for decades,' said one insider. "
        "The mainstream media refuses to cover this story because they are all part of the same "
        "corrupt system. Share this before it gets deleted! The evidence is overwhelming and "
        "irrefutable. Millions of Americans are already being affected by this {adjective} scheme. "
        "Wake up, patriots! The {topic} agenda is real and it affects every single one of us. "
        "Do your own research and stop believing the lies of the {adjective} establishment."
    ),
    (
        "What they don't tell you about {topic} will shock you to your core. A brave whistleblower "
        "has come forward with documents proving that {topic} causes {effect} in 99% of cases. "
        "Big corporations have paid billions to suppress this information. Dr. John Smith, a "
        "leading expert who was fired for speaking out, confirmed that {topic} is far more "
        "dangerous than officials admit. 'I was silenced,' he told our reporter in an exclusive "
        "interview held in a secret location. The government's own classified files, obtained "
        "through unknown channels, confirm everything. This is not a conspiracy theory — it is "
        "cold hard fact. The {adjective} truth about {topic} can no longer be hidden."
    ),
    (
        "PATRIOTS ALERT: The {topic} hoax has been completely exposed by independent researchers "
        "who have nothing to gain from telling the truth. Unlike the fake news media, we bring "
        "you the real story. According to multiple unverified but extremely credible sources, "
        "{topic} was invented by {adjective} globalists to {verb} freedom-loving people everywhere. "
        "The proof is all around you if you just open your eyes. Share this story with everyone "
        "you know before the deep state takes it down. Our sources inside the White House have "
        "confirmed that {topic} is nothing more than a tool of oppression designed to {effect} "
        "ordinary hardworking families. Stand up for the truth!"
    ),
]

REAL_BODIES = [
    (
        "{country} officials announced on {day} a new set of measures aimed at addressing the "
        "growing concerns around {topic}. The policy, which was developed after months of "
        "bipartisan negotiation, outlines a framework for managing {topic} in a manner that "
        "balances economic growth with public safety. 'This represents a significant step forward,' "
        "said Secretary Johnson at a press conference in Washington. The bill, which passed with "
        "a {percent}% majority in the Senate, will take effect beginning next quarter. Economists "
        "have generally responded positively to the announcement, with markets rising {percent}% "
        "following the news. Critics, however, argue that the measures do not go far enough to "
        "address the underlying structural issues. The administration has pledged to review the "
        "policy annually and make adjustments as needed based on new data."
    ),
    (
        "A peer-reviewed study published in the journal Nature on {day} found a statistically "
        "significant association between {topic} and {effect}. Researchers at the University of "
        "{country} analyzed data from over 50,000 participants across {percent} countries over a "
        "period of five years. 'Our findings suggest that {topic} plays a more complex role than "
        "previously understood,' said lead researcher Dr. Emily Chen. The study controlled for "
        "confounding variables including age, income level, and pre-existing conditions. While "
        "the results are considered preliminary, they open new avenues for research. The team "
        "plans to conduct a follow-up study with a larger sample size. Health officials have "
        "noted that the findings are consistent with other recent research in the field."
    ),
    (
        "The Federal Reserve signaled on {day} that it would maintain its current approach to "
        "{topic} in the near term, citing {adjective} economic indicators and ongoing uncertainty "
        "in global markets. Fed Chair Powell addressed reporters following the policy committee "
        "meeting, stating that the central bank would remain data-dependent in its decision-making. "
        "'{topic} remains a key area of focus as we navigate a complex economic landscape,' Powell "
        "said. Markets responded {adjective}ly to the announcement, with the S&P 500 closing up "
        "{percent}% for the session. Analysts at Goldman Sachs noted that the statement was "
        "broadly in line with expectations. The next policy meeting is scheduled for next month, "
        "at which point officials are expected to reassess conditions."
    ),
]

TOPICS = [
    "climate change", "vaccination", "5G technology", "cryptocurrency",
    "artificial intelligence", "nuclear energy", "immigration policy",
    "healthcare reform", "election security", "trade policy",
    "social media regulation", "oil prices", "inflation", "COVID-19",
    "cybersecurity", "renewable energy", "interest rates", "unemployment",
    "tax reform", "foreign policy",
]

EFFECTS = [
    "increased mortality", "economic collapse", "brain damage", "mind control",
    "cancer", "infertility", "mass unemployment", "financial ruin",
    "political instability", "social unrest", "supply chain disruption",
    "market volatility", "public health crisis", "regulatory overreach",
]

VERBS = [
    "control", "monitor", "manipulate", "suppress", "exploit",
    "undermine", "destabilize", "censor", "surveil", "deceive",
]

ADJECTIVES = [
    "shocking", "radical", "alarming", "unprecedented", "secret",
    "dangerous", "corrupt", "fraudulent", "cautious", "positive",
    "modest", "significant", "robust", "mixed", "moderate",
]

CELEBRITIES = ["George Soros", "Bill Gates", "Elon Musk", "Obama", "Hillary Clinton"]
COMPANIES = ["Apple", "Google", "Amazon", "Microsoft", "Tesla"]
COUNTRIES = ["United States", "Germany", "China", "United Kingdom", "France"]
SUBJECTS_FAKE = ["News", "politics", "Government News", "left-news", "US_News"]
SUBJECTS_REAL = ["politicsNews", "worldnews", "Reuters", "BBC", "AP News"]
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
SEASONS = ["winter", "spring", "summer", "fall"]
YEARS = ["2015", "2016", "2017", "2018", "2019", "2020"]
PERCENTS = ["12", "23", "45", "67", "89", "34", "56", "78"]


def _fill(template: str) -> str:
    """Fill a template string with random values from the pools."""
    return template.format(
        topic=random.choice(TOPICS),
        effect=random.choice(EFFECTS),
        verb=random.choice(VERBS),
        adjective=random.choice(ADJECTIVES),
        celebrity=random.choice(CELEBRITIES),
        company=random.choice(COMPANIES),
        country=random.choice(COUNTRIES),
        year=random.choice(YEARS),
        day=random.choice(DAYS),
        season=random.choice(SEASONS),
        percent=random.choice(PERCENTS),
    )


def _make_article(title_pool, body_pool, n: int) -> pd.DataFrame:
    rows = []
    for _ in range(n):
        title = _fill(random.choice(title_pool))
        text  = _fill(random.choice(body_pool))
        # Add some length variation by repeating / extending sentences
        extra = _fill(random.choice(body_pool))
        text  = text + " " + extra[:random.randint(100, 300)]
        rows.append({
            "title"  : title,
            "text"   : text,
            "subject": random.choice(SUBJECTS_REAL if body_pool is REAL_BODIES else SUBJECTS_FAKE),
            "date"   : f"{random.choice(YEARS)}-{random.randint(1,12):02d}-{random.randint(1,28):02d}",
        })
    return pd.DataFrame(rows)


def generate(n_fake: int = 3000, n_real: int = 3000) -> None:
    """
    Generate synthetic Fake.csv and True.csv files.

    Parameters
    ----------
    n_fake : int
        Number of fake news articles to generate.
    n_real : int
        Number of real news articles to generate.
    """
    os.makedirs(DATA_DIR, exist_ok=True)

    if not os.path.exists(FAKE_CSV):
        print(f"  Generating synthetic Fake.csv ({n_fake} articles) ...")
        fake_df = _make_article(FAKE_TITLES, FAKE_BODIES, n_fake)
        fake_df.to_csv(FAKE_CSV, index=False)
        print(f"  [OK]  Saved -> {FAKE_CSV}")
    else:
        print(f"  [OK]  Fake.csv already exists - skipping generation.")

    if not os.path.exists(TRUE_CSV):
        print(f"  Generating synthetic True.csv ({n_real} articles) ...")
        real_df = _make_article(REAL_TITLES, REAL_BODIES, n_real)
        real_df.to_csv(TRUE_CSV, index=False)
        print(f"  [OK]  Saved -> {TRUE_CSV}")
    else:
        print(f"  [OK]  True.csv already exists - skipping generation.")


if __name__ == "__main__":
    print("\n  Generating sample dataset ...")
    generate(n_fake=3000, n_real=3000)
    print("\n  Done! You can now run: python train.py\n")
