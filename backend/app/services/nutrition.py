"""Deterministic nutrition estimates for recipes (energy and macronutrients).

TheMealDB has no nutrition data, so it is estimated from the ingredient lines: each
ingredient name is matched against a small food lexicon (values per 100 g, rounded from
USDA FoodData Central), and the free-text amount (`1.5` + `cups`, `200` + `g`, `2` +
`large`) is converted to grams with per-food piece weights and densities.

This is an estimate, not a lab analysis. `RecipeNutrition.coverage` says how much of the
recipe the lexicon recognized; ingredients it doesn't know contribute nothing. The lexicon
also says which foods are perishable, which the meal planner uses to minimize waste.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Final

from app.core.config import settings
from app.models.recipe import Recipe
from app.schemas.nutrition import Nutrients
from app.services.ingredient_text import Tokens, contains_phrase, tokenize


@dataclass(frozen=True, slots=True)
class Food:
    """A lexicon entry: nutrients per 100 g plus what's needed to convert amounts."""

    name: str
    per_100g: Nutrients
    # Weight of one piece ("2 eggs", "1 large onion"), if the food comes in pieces.
    piece_g: float | None
    # Grams per millilitre, to convert spoons and cups.
    density: float
    perishable: bool


def _food(
    names: str,
    kcal: float,
    protein: float,
    carbs: float,
    fat: float,
    *,
    piece: float | None = None,
    density: float = 1.0,
    perishable: bool = False,
) -> tuple[tuple[Tokens, ...], Food]:
    """Build a lexicon entry, matched by any of the comma-separated `names`.

    Args:
        names: Comma-separated names; the first one is the entry's name.
        kcal: Energy per 100 g.
        protein: Protein per 100 g, in grams.
        carbs: Carbohydrates per 100 g, in grams.
        fat: Fat per 100 g, in grams.
        piece: Weight of one piece in grams, if the food comes in pieces.
        density: Grams per millilitre, to convert spoons and cups.
        perishable: Whether it spoils within days once bought.

    Returns:
        The tokenized names and the food.
    """
    phrases = tuple(tokens for part in names.split(",") if (tokens := tokenize(part)))
    label = names.split(",")[0].strip()
    return phrases, Food(label, Nutrients(kcal, protein, carbs, fat), piece, density, perishable)


# The longest matching phrase wins, so "chicken stock" is stock, not chicken, and
# "coconut milk" isn't milk. Values are per 100 g of the food as bought (raw, dry, canned).
_LEXICON: Final = (
    # --- Meat, fish, eggs -----------------------------------------------------------
    _food("chicken breast, chicken fillet", 165, 31, 0, 3.6, piece=170, perishable=True),
    _food("chicken thigh", 209, 26, 0, 10.9, piece=110, perishable=True),
    _food("chicken leg, chicken drumstick", 214, 27, 0, 11, piece=150, perishable=True),
    _food("chicken wing", 203, 30, 0, 8, piece=35, perishable=True),
    _food("chicken", 215, 19, 0, 15, piece=200, perishable=True),
    _food("turkey", 189, 29, 0, 7, perishable=True),
    _food("minced beef, beef mince, ground beef, mince", 250, 26, 0, 17, perishable=True),
    _food(
        "beef, steak, sirloin, brisket, veal, chuck, oxtail, short rib, ribeye, rib eye",
        250,
        26,
        0,
        15,
        piece=250,
        perishable=True,
    ),
    _food("lamb, mutton, goat", 282, 25, 0, 20, perishable=True),
    _food("pork, pork chop, pork belly", 242, 27, 0, 14, piece=200, perishable=True),
    _food("bacon, pancetta, lardon", 541, 37, 1.4, 42, piece=15, perishable=True),
    _food("ham, prosciutto, gammon", 145, 21, 1.5, 6, piece=15, perishable=True),
    _food("sausage, kielbasa, frankfurter, hot dog", 301, 12, 2, 27, piece=60, perishable=True),
    _food("chorizo, salami, pepperoni", 455, 24, 2, 38, perishable=True),
    _food("duck", 337, 19, 0, 28, piece=300, perishable=True),
    _food("salmon, trout, mackerel", 208, 20, 0, 13, piece=150, perishable=True),
    _food("tuna", 116, 26, 0, 1, piece=150, perishable=True),
    _food(
        "white fish, fish, cod, codfish, barramundi, haddock, hake, pollock, tilapia, sea bass,"
        " monkfish, plaice",
        82,
        18,
        0,
        0.7,
        piece=150,
        perishable=True,
    ),
    _food("prawn, shrimp, king prawn, crab, lobster", 99, 24, 0.2, 0.3, piece=15, perishable=True),
    _food("mussel, clam, squid, calamari, scallop, oyster", 86, 15, 3.5, 1.5, perishable=True),
    _food("egg", 143, 12.6, 0.7, 9.5, piece=50, perishable=True),
    _food("egg yolk", 322, 16, 3.6, 27, piece=17, perishable=True),
    _food("egg white", 52, 11, 0.7, 0.2, piece=33, perishable=True),
    _food("tofu", 76, 8, 1.9, 4.8, piece=400, perishable=True),
    # --- Dairy and alternatives -----------------------------------------------------
    _food("milk, whole milk", 61, 3.2, 4.8, 3.3, density=1.03, perishable=True),
    _food("almond milk, oat milk, soy milk, soya milk, rice milk", 40, 1, 6, 1.5),
    _food("butter, unsalted butter, ghee", 717, 0.9, 0.1, 81, density=0.96),
    _food("cream", 300, 2.5, 3, 30, perishable=True),
    _food("double cream, heavy cream, whipping cream", 340, 2.8, 2.7, 36, perishable=True),
    _food("single cream, light cream", 193, 3, 4, 19, perishable=True),
    _food("sour cream, creme fraiche", 250, 2.4, 3.5, 25, perishable=True),
    _food(
        "cheese, cheddar, gruyere, gouda, cheddar cheese, brie, camembert, stilton, blue cheese,"
        " emmental, manchego, edam",
        400,
        25,
        1.3,
        33,
        density=0.45,
    ),
    _food("parmesan, parmesan cheese, pecorino", 431, 38, 4, 29, density=0.4),
    _food("mozzarella", 280, 28, 3, 17, piece=125, perishable=True),
    _food("feta, goat cheese, halloumi", 264, 14, 4, 21, perishable=True),
    _food("cream cheese, mascarpone", 400, 6, 4, 40, perishable=True),
    _food("ricotta, cottage cheese", 174, 11, 3, 13, perishable=True),
    _food("yogurt, yoghurt, natural yogurt", 61, 3.5, 4.7, 3.3, perishable=True),
    _food("greek yogurt, greek yoghurt", 97, 9, 4, 5, perishable=True),
    _food("coconut milk", 197, 2, 3, 21),
    _food("coconut cream", 330, 3.6, 6.6, 35),
    # --- Grains, starches, pulses ---------------------------------------------------
    _food(
        "rice, basmati rice, long grain rice, risotto rice, arborio",
        360,
        6.6,
        79,
        0.6,
        density=0.85,
    ),
    _food("rice noodle, rice vermicelli", 364, 6, 80, 0.6),
    _food(
        "pasta, spaghetti, penne, macaroni, linguine, fusilli, tagliatelle, fettuccine,"
        " lasagne, lasagna, rigatoni, farfalle, orzo, noodle",
        371,
        13,
        75,
        1.5,
        density=0.45,
    ),
    _food("egg noodle", 384, 14, 71, 4.4),
    _food("flour, plain flour, self raising flour, bread flour", 364, 10, 76, 1, density=0.53),
    _food("cornflour, corn flour, cornstarch, corn starch", 381, 0.3, 91, 0.1, density=0.6),
    _food("bread, baguette, ciabatta, bun, roll, pitta, pita, naan", 265, 9, 49, 3.2, piece=35),
    _food("breadcrumb, panko", 395, 13, 72, 5, density=0.45),
    _food("tortilla, wrap", 310, 8, 52, 8, piece=45),
    _food("puff pastry, shortcrust pastry, pastry, filo", 400, 6, 40, 25),
    _food("potato", 77, 2, 17, 0.1, piece=170),
    _food("sweet potato", 86, 1.6, 20, 0.1, piece=150),
    _food("oat, rolled oat, porridge oat", 389, 17, 66, 7, density=0.4),
    _food("couscous, bulgur", 376, 13, 77, 0.6, density=0.7),
    _food("quinoa, buckwheat, millet, pearl barley", 368, 14, 64, 6, density=0.75),
    _food("polenta, cornmeal", 370, 8, 79, 1.7, density=0.7),
    _food("lentil, red lentil, green lentil", 352, 25, 63, 1, density=0.8),
    _food("chickpea, garbanzo", 139, 7, 23, 2),
    _food(
        "bean, kidney bean, black bean, cannellini bean, butter bean, haricot bean, pinto bean",
        110,
        7,
        18,
        0.5,
    ),
    # --- Vegetables -----------------------------------------------------------------
    _food("onion, red onion, white onion, shallot, challot", 40, 1.1, 9.3, 0.1, piece=150),
    _food("spring onion, green onion, scallion", 32, 1.8, 7.3, 0.2, piece=15, perishable=True),
    _food("garlic, garlic clove", 149, 6.4, 33, 0.5, piece=5),
    _food("tomato, beef tomato, plum tomato", 18, 0.9, 3.9, 0.2, piece=120, perishable=True),
    _food("cherry tomato", 18, 0.9, 3.9, 0.2, piece=15, perishable=True),
    _food("chopped tomato, tinned tomato, canned tomato, passata", 24, 1.2, 4.4, 0.2),
    _food("tomato puree, tomato paste", 82, 4.3, 19, 0.5, density=1.1),
    _food("carrot", 41, 0.9, 10, 0.2, piece=60, perishable=True),
    _food("celery", 16, 0.7, 3, 0.2, piece=40, perishable=True),
    _food(
        "red pepper, green pepper, yellow pepper, bell pepper, sweet pepper, capsicum,"
        " roasted pepper, roasted red pepper, piquillo pepper",
        31,
        1,
        6,
        0.3,
        piece=150,
        perishable=True,
    ),
    _food(
        "chilli, chili, chillies, chilies, green chilli, red chilli, jalapeno, scotch bonnet",
        40,
        2,
        9,
        0.4,
        piece=15,
        perishable=True,
    ),
    _food("spinach, baby spinach, kale, chard", 23, 2.9, 3.6, 0.4, perishable=True),
    _food("mushroom", 22, 3.1, 3.3, 0.3, piece=18, perishable=True),
    _food("courgette, zucchini", 17, 1.2, 3.1, 0.3, piece=200, perishable=True),
    _food("aubergine, eggplant", 25, 1, 6, 0.2, piece=250, perishable=True),
    _food("broccoli", 34, 2.8, 7, 0.4, piece=300, perishable=True),
    _food("cauliflower", 25, 1.9, 5, 0.3, piece=600, perishable=True),
    _food("cabbage", 25, 1.3, 6, 0.1, piece=900, perishable=True),
    _food("lettuce, rocket, arugula, salad leaf", 15, 1.4, 2.9, 0.2, piece=300, perishable=True),
    _food("cucumber", 15, 0.7, 3.6, 0.1, piece=300, perishable=True),
    _food("leek", 61, 1.5, 14, 0.3, piece=150, perishable=True),
    _food("pea, frozen pea, petit pois", 81, 5.4, 14, 0.4),
    _food("sweetcorn, corn", 86, 3.3, 19, 1.4),
    _food("green bean, runner bean, asparagus", 31, 1.8, 7, 0.2, perishable=True),
    _food("avocado", 160, 2, 9, 15, piece=150, perishable=True),
    _food("ginger", 80, 1.8, 18, 0.8, piece=15, perishable=True),
    _food("olive", 115, 0.8, 6, 11),
    # --- Fruit ----------------------------------------------------------------------
    _food("lemon", 29, 1.1, 9, 0.3, piece=100, perishable=True),
    _food("lime", 30, 0.7, 10.5, 0.2, piece=65, perishable=True),
    _food("lemon juice, lime juice", 22, 0.4, 6.9, 0.2),
    _food(
        "mango, peach, pineapple, apricot, pear, plum, nectarine, kiwi, grape",
        55,
        0.7,
        14,
        0.3,
        piece=150,
        perishable=True,
    ),
    _food("apple", 52, 0.3, 14, 0.2, piece=180, perishable=True),
    _food("banana", 89, 1.1, 23, 0.3, piece=120, perishable=True),
    _food("orange", 47, 0.9, 12, 0.1, piece=150, perishable=True),
    _food(
        "berry, strawberry, raspberry, blueberry, blackberry, cranberry",
        50,
        1,
        12,
        0.3,
        piece=12,
        perishable=True,
    ),
    _food(
        "raisin, sultana, currant, dried fruit, date, dried apricot, prune, dried fig,"
        " candied peel",
        299,
        3,
        79,
        0.5,
        density=0.6,
    ),
    _food("coconut, desiccated coconut", 660, 7, 24, 65, density=0.35),
    # --- Fats, nuts, sweet ----------------------------------------------------------
    _food(
        "oil, olive oil, vegetable oil, sunflower oil, sesame oil",
        884,
        0,
        0,
        100,
        density=0.92,
    ),
    _food(
        "nut, almond, walnut, cashew, peanut, pine nut, hazelnut, pecan, pistachio",
        600,
        20,
        20,
        52,
        density=0.55,
    ),
    _food("peanut butter, almond butter, tahini", 590, 22, 20, 51, density=1.05),
    _food("sugar, caster sugar, brown sugar, granulated sugar", 387, 0, 100, 0, density=0.85),
    _food("icing sugar, powdered sugar", 389, 0, 100, 0, density=0.5),
    _food(
        "honey, maple syrup, golden syrup, syrup, treacle, molasses", 304, 0.3, 80, 0, density=1.4
    ),
    _food("jam, marmalade", 250, 0.4, 49, 0.1, density=1.3),
    _food("chocolate, dark chocolate, chocolate chip", 546, 5, 61, 31),
    _food("cocoa, cocoa powder", 228, 20, 58, 14, density=0.4),
    # --- Sauces, liquids, condiments ------------------------------------------------
    _food("soy sauce, tamari", 53, 8, 5, 0.6, density=1.2),
    _food(
        "fish sauce, oyster sauce, hoisin, teriyaki, worcestershire sauce",
        100,
        2,
        20,
        0.5,
        density=1.2,
    ),
    _food("mayonnaise, mayo", 680, 1, 0.6, 75, density=0.95),
    _food(
        "ketchup, tomato ketchup, bbq sauce, barbecue sauce, barbeque sauce, salsa",
        112,
        1.7,
        26,
        0.1,
        density=1.15,
    ),
    _food("mustard, dijon mustard", 66, 4, 6, 3),
    _food("pesto", 400, 5, 6, 40),
    _food("vinegar, balsamic vinegar, red wine vinegar, rice vinegar", 20, 0, 1, 0),
    _food("wine, red wine, white wine, sherry, rice wine, mirin", 85, 0.1, 2.6, 0),
    _food("beer, cider, stout, ale", 43, 0.5, 3.6, 0),
    _food(
        "stock, broth, bouillon, stock cube, chicken stock, beef stock, vegetable stock,"
        " fish stock, chicken broth, beef broth",
        15,
        1,
        1,
        0.5,
        piece=10,
    ),
    # --- More foods TheMealDB often uses ---------------------------------------------
    _food("lard, suet, shortening, goose fat, duck fat, dripping", 900, 0, 0, 100, density=0.9),
    _food(
        "root vegetable, beetroot, swede, turnip, parsnip, radish, celeriac, fennel, pumpkin,"
        " squash, butternut squash",
        40,
        1.2,
        9,
        0.2,
        piece=500,
        perishable=True,
    ),
    _food("plantain", 122, 1.3, 32, 0.4, piece=180, perishable=True),
    _food("sauerkraut, pickle, gherkin, kimchi", 19, 1, 4, 0.1),
    _food(
        "harissa, hot sauce, hotsauce, sriracha, tabasco, tobasco, curry paste, tamarind,"
        " chili sauce, chilli sauce",
        60,
        2,
        10,
        2,
    ),
    _food("chimichurri, salsa verde, tapenade", 400, 2, 4, 42),
    _food(
        "sesame seed, poppy seed, chia seed, sunflower seed, pumpkin seed, flaxseed",
        573,
        18,
        23,
        50,
        density=0.6,
    ),
    _food("starch, potato starch, tapioca, semolina, arrowroot", 360, 2, 87, 0.3, density=0.6),
    _food("condensed milk, dulce de leche", 321, 8, 54, 9, density=1.3),
    _food("custard", 122, 4, 17, 4, perishable=True),
    _food("marzipan, almond paste", 444, 9, 50, 24),
    _food(
        "biscuit, digestive biscuit, cookie, sponge finger, ladyfinger", 480, 6, 65, 22, piece=15
    ),
    _food(
        "brandy, rum, vodka, whisky, whiskey, gin, cognac, liqueur, grand marnier, amaretto",
        231,
        0,
        0,
        0,
    ),
    # --- Negligible: herbs, spices, seasoning ---------------------------------------
    _food(
        "parsley, coriander, cilantro, basil, mint, dill, chive, tarragon, fresh herb, lemongrass",
        36,
        3,
        6,
        0.8,
        piece=1,
        perishable=True,
    ),
    _food(
        "spice, thyme, rosemary, sage, oregano, marjoram, bay leaf, bay leave, caraway,"
        " dried herb, mixed herb, herbes de provence,"
        " paprika, smoked paprika, cumin, turmeric, cinnamon, nutmeg, clove, cardamom,"
        " coriander seed, ground coriander, chilli powder, chili powder, chilli flake,"
        " red pepper flake, cayenne, curry powder, garam masala, five spice, allspice,"
        " star anise, fennel seed, mustard seed, saffron, garlic powder, onion powder,"
        " ground ginger, vanilla, vanilla extract, baking powder, bicarbonate of soda,"
        " baking soda, yeast, gelatine, black pepper, white pepper, pepper, peppercorn",
        300,
        12,
        50,
        10,
        piece=1,
        density=0.5,
    ),
    _food("salt, sea salt, water, ice, cold water, boiling water, salt and pepper", 0, 0, 0, 0),
)

# (phrase, food), longest phrase first so the most specific entry wins; ties keep table order.
_PHRASES: Final = sorted(
    ((phrase, food) for phrases, food in _LEXICON for phrase in phrases),
    key=lambda item: -len(item[0]),
)
# Words that mark a perishable food as shelf-stable ("dried parsley", "frozen spinach").
_SHELF_STABLE: Final = frozenset({"dried", "dry", "ground", "frozen", "tinned", "canned", "powder"})


def match_food(ingredient: str) -> Food | None:
    """Find the lexicon entry for an ingredient name (the longest matching phrase wins).

    Args:
        ingredient: An ingredient name.

    Returns:
        The food, or `None` if the lexicon doesn't know it.
    """
    tokens = tokenize(ingredient)
    return next((food for phrase, food in _PHRASES if contains_phrase(tokens, phrase)), None)


def is_perishable(ingredient: str) -> bool:
    """Check whether an ingredient spoils within days once bought (fresh produce, meat, dairy).

    Args:
        ingredient: An ingredient name.

    Returns:
        `True` for perishable foods, unless the name marks them shelf-stable ("dried").
    """
    food = match_food(ingredient)
    if food is None or not food.perishable:
        return False
    return not _SHELF_STABLE.intersection(tokenize(ingredient))


# --- Amounts -------------------------------------------------------------------------

_GRAMS: Final = {
    "g": 1.0, "gr": 1.0, "gram": 1.0, "gramme": 1.0, "kg": 1000.0, "kilo": 1000.0,
    "kilogram": 1000.0, "mg": 0.001, "oz": 28.35, "ounce": 28.35, "lb": 453.6, "lbs": 453.6,
    "pound": 453.6,
}  # fmt: skip
_MILLILITRES: Final = {
    "ml": 1.0, "millilitre": 1.0, "milliliter": 1.0, "cl": 10.0, "dl": 100.0, "l": 1000.0,
    "litre": 1000.0, "liter": 1000.0, "tsp": 5.0, "teaspoon": 5.0, "tbsp": 15.0, "tbs": 15.0,
    "tblsp": 15.0, "tbl": 15.0, "tablespoon": 15.0, "dessertspoon": 10.0, "cup": 240.0,
    "pint": 568.0, "pt": 568.0, "floz": 29.6, "splash": 10.0, "drizzle": 10.0,
    "dash": 0.6, "glass": 150.0, "shot": 30.0,
}  # fmt: skip
# Packages and handfuls, in grams.
_PACKAGES: Final = {
    "can": 400.0, "tin": 400.0, "jar": 300.0, "packet": 250.0, "pack": 250.0,
    "package": 250.0, "bag": 250.0, "carton": 500.0, "bunch": 50.0, "handful": 30.0,
    "pinch": 0.4, "sprig": 1.0, "knob": 15.0, "stick": 40.0, "stalk": 40.0, "slice": 25.0,
    "rasher": 25.0, "sprinkling": 1.0, "sprinkle": 1.0,
}  # fmt: skip
# Words that scale a piece ("1 large onion"); other words with a number count pieces.
_PIECE_SIZES: Final = {"large": 1.3, "big": 1.3, "medium": 1.0, "small": 0.7, "mini": 0.5}
# Amount assumed when the measure gives no number ("to taste", "garnish", none at all).
_UNQUANTIFIED_G: Final = 5.0
_SEASONING_WORDS: Final = frozenset({"taste", "season", "seasoning", "garnish", "serve", "dust"})
# One piece of a food without a known piece weight.
_DEFAULT_PIECE_G: Final = 100.0


_UNIT_WORD: Final = re.compile(r"[a-z]+")
# Recipes listing a lot of oil fry in it: count what's absorbed, not what's in the pan.
_OIL_KEPT_G: Final = 60.0
_OIL_ABSORBED: Final = 0.1


def amount_in_grams(food: Food, quantity: float | None, unit: str | None) -> float:
    """Convert a parsed measure (`2` + `tbsp`, `None` + `pinch`) to grams of a food.

    Args:
        food: The lexicon entry, for its density and piece weight.
        quantity: The amount, if given.
        unit: The unit or free-text measure, if any.

    Returns:
        The estimated weight in grams.
    """
    words = _UNIT_WORD.findall((unit or "").lower().replace("fl oz", "floz"))
    count = quantity if quantity is not None else 1.0
    for word in words:
        singular = word[:-1] if word.endswith("s") and len(word) > 3 else word
        for key in (word, singular):
            if key in _GRAMS:
                return count * _GRAMS[key]
            if key in _MILLILITRES:
                return count * _MILLILITRES[key] * food.density
            if key in _PACKAGES:
                return count * _PACKAGES[key]
        if word in _SEASONING_WORDS and quantity is None:
            return _UNQUANTIFIED_G * 0.2
    if quantity is None:
        return _UNQUANTIFIED_G if words or food.piece_g is None else food.piece_g
    size = next((_PIECE_SIZES[word] for word in words if word in _PIECE_SIZES), 1.0)
    return quantity * size * (food.piece_g or _DEFAULT_PIECE_G)


# --- Recipes -------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class RecipeNutrition:
    """A recipe's estimated nutrition, in total and per serving."""

    total: Nutrients
    servings: int
    # Share (0-1) of the recipe's ingredient lines found in the lexicon.
    coverage: float
    unmatched: tuple[str, ...]

    @property
    def per_serving(self) -> Nutrients:
        """Compute the nutrients of one serving.

        Returns:
            The total divided by the servings.
        """
        return self.total.scaled(1 / self.servings)


_SERVING_MAX_G: Final = 450.0
_SERVING_MAX_KCAL: Final = 700.0
_MAX_SERVINGS: Final = 10


def estimate_servings(grams: float, kcal: float) -> int:
    """Estimate how many servings a recipe of this weight and energy makes.

    Args:
        grams: The recipe's total weight.
        kcal: Its total energy.

    Returns:
        1 to 10 servings (see `estimate_recipe`); the default without recognized amounts.
    """
    if grams <= 0:
        return settings.default_recipe_servings
    servings = round(max(grams / _SERVING_MAX_G, kcal / _SERVING_MAX_KCAL))
    return max(1, min(servings, _MAX_SERVINGS))


def estimate_recipe(recipe: Recipe) -> RecipeNutrition:
    """Estimate a recipe's nutrition from its ingredient lines.

    TheMealDB doesn't say how many people a recipe serves, so it's estimated from the
    recipe's size: a serving is at most about 450 g or 700 kcal (with at least one and at
    most ten servings). Without recognized amounts, `default_recipe_servings` is assumed.

    Args:
        recipe: The recipe, with its ingredients loaded.

    Returns:
        The total, servings, lexicon coverage and unrecognized ingredients.
    """
    found: list[Nutrients] = []
    unmatched: list[str] = []
    grams_total = 0.0
    for line in recipe.ingredients:
        name = line.ingredient.name
        food = match_food(name)
        if food is None:
            unmatched.append(name)
            continue
        grams = amount_in_grams(food, line.quantity, line.unit)
        if food.name == "oil" and grams > _OIL_KEPT_G:
            grams = _OIL_KEPT_G + _OIL_ABSORBED * (grams - _OIL_KEPT_G)
        grams_total += grams
        found.append(food.per_100g.scaled(grams / 100))
    lines = len(recipe.ingredients)
    coverage = (lines - len(unmatched)) / lines if lines else 0.0
    energy = sum(found, Nutrients())
    return RecipeNutrition(
        total=energy,
        servings=estimate_servings(grams_total, energy.kcal),
        coverage=round(coverage, 3),
        unmatched=tuple(unmatched),
    )


def meal_nutrition(recipe: Recipe, servings: float) -> Nutrients:
    """Estimate the nutrition of a number of servings of a recipe.

    Args:
        recipe: The recipe, with its ingredients loaded.
        servings: Servings eaten.

    Returns:
        The estimated nutrients of those servings.
    """
    return estimate_recipe(recipe).per_serving.scaled(servings)
