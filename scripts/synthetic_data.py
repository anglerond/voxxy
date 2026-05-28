"""
Generate a synthetic dataset of French social posts to validate the topic
analyzer and the keyword spread tracker.

Topic structure (designed to make cross-account spread testable):

                          | verdant.studio | longstride.run | tertiarycoffee
    mode_durable          |   primary      |                |
    equipement_running    |                |   primary      |
    cafe_specialite       |                |                |   primary
    voyages_sourcing      |   shared       |                |   shared
    nutrition_bienetre    |                |   shared       |   shared
    engagement_local      |   shared       |   shared       |
    lifestyle_general     |   shared       |   shared       |   shared

Each account: ~70% of posts from its primary theme, ~30% spread across
its shared themes. This yields four spread patterns:
    - 3 themes that should appear in exactly 1 account (the primaries)
    - 3 themes that should appear in exactly 2 accounts (the pairs)
    - 1 theme that should appear in all 3 accounts (lifestyle_general)

All text is in French. Downstream analysis will need:
    - A multilingual sentence-transformer
      (e.g. paraphrase-multilingual-MiniLM-L12-v2) instead of all-MiniLM-L6-v2
    - A French stopword list (sklearn's stop_words='english' is wrong here)
    - A Unicode-aware token_pattern in CountVectorizer (the default a-zA-Z
      pattern silently drops accented words like 'durabilité')

Follower history (see data_contract.md §2.1 and §6.1):
Each account has a per-week ``follower_trajectory`` modelling realistic
ingestion: weekly snapshots of follower_count with a timestamp. Posts in
week W carry the count and sampling time of week W's snapshot. This
exercises:
    - The compressed time-series build in _io_utils.build_follower_history
      (multiple posts share a sampling timestamp → deduped to one entry)
    - The point-in-time lookup in follower_count_at (a post in week 2
      sees the week-2 count, not the latest count)
    - Stage 3's weighted_reach evolution over time

tertiarycoffee deliberately includes a viral jump (28K → 72K at week 7)
so that any keyword it adopts shows a visible reach discontinuity in the
animation. Quiet datasets won't surface bugs in the temporal machinery.
"""
from __future__ import annotations
import json
import random
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

random.seed(42)

# --- Theme templates ------------------------------------------------------
# {materiau}, {pays}, {ville}, {distance} are filled by the formatter.
# Not every template uses every variable; str.format ignores unused kwargs.

THEMES: dict[str, list[str]] = {
    "mode_durable": [
        "Notre nouvelle collection en {materiau}. Zéro déchet, fabriquée {pays_au}.",
        "Pourquoi nous utilisons du {materiau} — et comment cela transforme notre chaîne d'approvisionnement.",
        "Coulisses : nos tissus teints avec des pigments végétaux, sans solvants.",
        "La mode lente n'est pas une tendance, c'est un engagement. #durabilité #modeéthique",
        "Notre programme de seconde main est de retour : renvoyez vos pièces, recevez un crédit.",
        "Rencontrez les artisans qui cousent chaque pièce {pays_au}.",
        "Transparence sur les prix : voici exactement ce que coûte la fabrication d'une veste en {materiau}.",
        "Nos coupes minimalistes en {materiau}, pensées pour durer dix ans.",
        "Recyclage textile : ce que vos vieux pulls deviennent réellement.",
        "Comment certifier un tissu réellement durable. Notre guide en cinq points.",
    ],
    "equipement_running": [
        "Nouvelles chaussures de trail demain — testées sur {distance}km dans les montagnes {pays_du}.",
        "Plaque carbone ou pas ? Notre avis sur les chaussures de compétition.",
        "Préparation marathon : les quatre paires que nos athlètes utilisent cette saison. #marathon",
        "Essentiels pour la sortie longue : gilet d'hydratation, pastilles de sel, une bonne playlist.",
        "La récupération compte. Pourquoi nous dormons dessus avant chaque course.",
        "Décryptage séance piste : 8x400 avec notre équipe pro.",
        "Du laboratoire : test des mousses de semelle dans notre centre {pays_au}.",
        "Programme d'entraînement marathon : douze semaines, trois sorties clés par semaine.",
        "Comment bien choisir ses chaussures selon sa foulée. Un guide rapide.",
        "Compte rendu compétition : nos athlètes sur le podium au championnat.",
    ],
    "cafe_specialite": [
        "L'origine de la semaine : un Gesha lavé {pays_du}. Notes de jasmin et de fruits à noyau.",
        "La recette espresso du jour : 18g en entrée, 38g en sortie, 28 secondes.",
        "Pourquoi nous torréfions clair. Un thread sur l'extraction de la clarté.",
        "Dégustation des nouveaux lots {pays_du} ce matin. La barre monte sans cesse.",
        "Bases de la méthode pour-over : température de l'eau, mouture, fleurissement.",
        "Notre nouveau café ouvre à {ville} le mois prochain.",
        "Carnet de torréfaction : profils ajustés cette semaine pour les lots récents.",
        "Pourquoi le grain de spécialité coûte plus cher, et pourquoi ça vaut la peine. #cafédespécialité",
        "Calibrage du moulin ce matin. Quelques grammes changent tout en tasse.",
        "Notre méthode d'évaluation des cafés : cinq critères, une note finale.",
    ],
    "voyages_sourcing": [
        "Cette semaine, départ {pays_au} pour rencontrer nos partenaires sur place.",
        "Visite des sites de production {pays_au}. Échanges directs avec les équipes locales.",
        "Carnet de voyage : trois jours {pays_au} chez nos fournisseurs.",
        "Sourcing {pays_au} : merci à nos partenaires pour leur accueil et leur expertise.",
        "Photos du voyage producteurs {pays_au}. Plus on échange, mieux on travaille.",
        "Pourquoi nous nous déplaçons systématiquement chez nos partenaires producteurs.",
        "Retour {pays_du} cette semaine. Beaucoup à raconter dans les prochains jours.",
    ],
    "nutrition_bienetre": [
        "Routine matinale : café noir, étirements, longue marche. Simple mais efficace.",
        "L'hydratation, c'est la base. Combien d'eau buvez-vous vraiment par jour ?",
        "Petit-déjeuner d'avant-course : avoine, banane, café. La même chose depuis dix ans.",
        "Ce que mange un athlète : zoom sur les apports d'une journée d'entraînement.",
        "Le sommeil profond, secret le plus sous-estimé de la performance.",
        "Magnésium, oméga 3, vitamine D : ce qu'on prend vraiment et ce qu'on ne prend pas.",
        "Pourquoi la régularité bat l'intensité, en alimentation comme en entraînement.",
    ],
    "engagement_local": [
        "Atelier ouvert ce samedi à {ville} : venez nous rencontrer.",
        "Notre engagement avec les associations locales : un point d'étape.",
        "Soutenir le tissu économique du quartier, ce n'est pas un slogan.",
        "Bénévolat ce week-end avec nos partenaires associatifs. Toutes les mains sont bienvenues.",
        "Un emploi local, c'est un savoir-faire préservé.",
        "Aujourd'hui, journée portes ouvertes à notre atelier de {ville}. On vous attend.",
        "Marché solidaire à {ville} samedi prochain. Nous y serons.",
    ],
    "lifestyle_general": [
        "Samedi matin : longue sortie, café tranquille, aucun plan.",
        "Notre rapport d'impact est en ligne. À lire sur notre site.",
        "Playlist du studio pour la semaine — lien en bio.",
        "Pop-up à {ville} ce week-end. Venez nous voir.",
        "Quelques nouveautés à découvrir bientôt. Restez connectés.",
        "Bonne fin de semaine à tous. À très vite.",
    ],
}

MATERIAUX = ["coton bio", "chanvre", "polyester recyclé", "lin", "Tencel"]

# Countries with their grammatical forms.
#   - pays_au:  "in/to <country>"     (au Portugal / en France / aux Pays-Bas)
#   - pays_du:  "of/from <country>"   (du Portugal / de France / d'Italie)
# French preposition rules depend on country gender and starting letter, so
# we precompute both forms instead of hand-writing every template variant.
PAYS_FORMS = [
    # (display_name,  pays_au,        pays_du)
    ("Portugal",      "au Portugal",  "du Portugal"),
    ("Kenya",         "au Kenya",     "du Kenya"),
    ("Japon",         "au Japon",     "du Japon"),
    ("Vietnam",       "au Vietnam",   "du Vietnam"),
    ("Colombie",      "en Colombie",  "de Colombie"),
    ("France",        "en France",    "de France"),
    ("Italie",        "en Italie",    "d'Italie"),
]
VILLES = ["Lyon", "Marseille", "Bordeaux", "Lille", "Toulouse", "Nantes"]
DISTANCES = [20, 40, 60, 80, 100, 150]

# --- Account configuration -----------------------------------------------
# Each account: a primary theme (~70% of posts) and a set of shared themes
# (~30% split across them). The shared sets are deliberately constructed
# so that each pair-overlap and the universal overlap are exercised.

ACCOUNTS = [
    {
        "handle": "verdant.studio",
        "platform": "instagram",
        "primary": "mode_durable",
        "shared": ["voyages_sourcing", "engagement_local", "lifestyle_general"],
        "n_posts": 95,
        # Established premium brand: large, slow steady growth.
        "follower_trajectory": [
            (0,  250_000),
            (4,  252_000),
            (8,  255_000),
            (12, 260_000),
        ],
    },
    {
        "handle": "longstride.run",
        "platform": "instagram",
        "primary": "equipement_running",
        "shared": ["nutrition_bienetre", "engagement_local", "lifestyle_general"],
        "n_posts": 90,
        # Mid-size performance brand: steady moderate growth.
        "follower_trajectory": [
            (0,  110_000),
            (3,  115_000),
            (6,  122_000),
            (9,  128_000),
            (12, 135_000),
        ],
    },
    {
        "handle": "tertiarycoffee",
        "platform": "tiktok",
        "primary": "cafe_specialite",
        "shared": ["voyages_sourcing", "nutrition_bienetre", "lifestyle_general"],
        "n_posts": 100,
        # TikTok account: small, then viral spike at week 7. The
        # discontinuity is intentional — it makes the point-in-time
        # weighted_reach behaviour visually obvious in Stage 3.
        "follower_trajectory": [
            (0,   28_000),
            (3,   32_000),
            (6,   38_000),
            (7,   72_000),   # viral jump
            (8,   80_000),
            (10,  88_000),
            (12,  95_000),
        ],
    },
]

PRIMARY_WEIGHT = 0.70  # 70% primary, 30% shared (uniform across shared)


def fill(template: str) -> str:
    pays_name, pays_au, pays_du = random.choice(PAYS_FORMS)
    return template.format(
        materiau=random.choice(MATERIAUX),
        pays=pays_name,           # bare name when grammar doesn't matter
        pays_au=pays_au,          # "au Portugal" / "en France" / "aux ..."
        pays_du=pays_du,          # "du Portugal" / "de France" / "d'Italie"
        ville=random.choice(VILLES),
        distance=random.choice(DISTANCES),
    )


def _followers_at(
    trajectory: list[tuple[int, int]],
    posted: datetime,
    start: datetime,
) -> tuple[int, datetime]:
    """Look up the follower count and snapshot timestamp for a post.

    ``trajectory`` is a list of ``(week_offset_from_start, follower_count)``
    in ascending week order. The most recent snapshot at or before
    ``posted`` is returned. Posts in the same week therefore share the same
    ``account_followers_at`` — which is exactly what realistic ingestion
    produces (a scraper runs weekly and stamps every fetched post with the
    current count).

    The returned ``sampled_at`` is the snapshot's *scheduled* moment
    (week boundary at 00:00 UTC), not the post's time. This is what makes
    the dedup pass in ``_io_utils.build_follower_history`` collapse a
    week of posts down to a single history entry.
    """
    days_since_start = (posted - start).total_seconds() / 86400.0
    weeks_since_start = days_since_start / 7.0

    best_count = trajectory[0][1]
    best_week = trajectory[0][0]
    for week, count in trajectory:
        if week <= weeks_since_start:
            best_count = count
            best_week = week
        else:
            break
    sampled_at = start + timedelta(weeks=best_week)
    return best_count, sampled_at


def generate() -> list[dict]:
    posts: list[dict] = []
    start = datetime.now(timezone.utc) - timedelta(days=90)
    pid = 0
    for acct in ACCOUNTS:
        trajectory = acct["follower_trajectory"]
        for _ in range(acct["n_posts"]):
            if random.random() < PRIMARY_WEIGHT:
                theme = acct["primary"]
            else:
                theme = random.choice(acct["shared"])
            text = fill(random.choice(THEMES[theme]))
            posted = start + timedelta(
                days=random.uniform(0, 90),
                hours=random.uniform(0, 24),
            )
            follower_count, sampled_at = _followers_at(trajectory, posted, start)
            posts.append({
                "post_id": f"p{pid:05d}",
                "account_id": acct["handle"],
                "platform": acct["platform"],
                "posted_at": posted.isoformat(),
                "text": text,
                "lang": "fr",
                "follower_count": follower_count,
                "account_followers_at": sampled_at.isoformat(),
                # Ground-truth label for evaluation — won't exist on real data.
                "_ground_truth_theme": theme,
            })
            pid += 1
    posts.sort(key=lambda p: p["posted_at"])
    return posts


REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT = REPO_ROOT / "data" / "01-normalize" / "synthetic_posts.jsonl"


def main() -> None:
    out = DEFAULT_OUTPUT
    out.parent.mkdir(exist_ok=True, parents=True)
    posts = generate()
    with out.open("w", encoding="utf-8") as f:
        for p in posts:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(f"Wrote {len(posts)} posts -> {out}")

    by_account = Counter(p["account_id"] for p in posts)
    by_theme = Counter(p["_ground_truth_theme"] for p in posts)
    print("\nPosts per account:")
    for k, v in by_account.items():
        print(f"  {k:25s} {v}")
    print("\nPosts per ground-truth theme:")
    for k, v in by_theme.most_common():
        print(f"  {k:25s} {v}")

    # Show the expected cross-account presence per theme
    print("\nAccounts each theme appears in (expected spread structure):")
    theme_accounts: dict[str, set[str]] = {}
    for p in posts:
        theme_accounts.setdefault(p["_ground_truth_theme"], set()).add(p["account_id"])
    for theme in THEMES:
        accts = sorted(theme_accounts.get(theme, set()))
        print(f"  {theme:25s} -> {len(accts)} account(s): {', '.join(accts)}")

    # Show follower trajectories so the user can eyeball the numbers
    # downstream (e.g. weighted_reach in Stage 3) against what was injected.
    print("\nFollower trajectories (week_offset → count):")
    for acct in ACCOUNTS:
        traj_str = "  ".join(f"w{w}={c:>7,}" for w, c in acct["follower_trajectory"])
        print(f"  {acct['handle']:25s} {traj_str}")


if __name__ == "__main__":
    main()
