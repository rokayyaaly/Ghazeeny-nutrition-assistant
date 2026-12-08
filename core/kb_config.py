"""Knowledge-base domain settings shared by the team.

Edit these once the team has the actual nutrition book / chapters.
Document names are NOT listed here: the Supervisor passes the real names
from the index at runtime via router.set_knowledge_base(...).
"""

KB_DESCRIPTION = (
    "A nutrition textbook: macronutrients (carbohydrates, proteins, fats), "
    "micronutrients (vitamins and minerals), water, energy balance and calories, "
    "digestion and absorption, dietary guidelines, nutrition across the life cycle, "
    "sports nutrition, weight management, and diet-related diseases."
)

KB_KEYWORDS = [
    "nutrition", "nutrient", "diet", "dietary", "food", "meal", "eating",
    "carbohydrate", "carbs", "sugar", "glucose", "fiber", "starch",
    "protein", "amino", "fat", "lipid", "cholesterol", "omega", "fatty",
    "vitamin", "mineral", "calcium", "iron", "zinc", "sodium", "potassium",
    "magnesium", "iodine", "folate", "antioxidant",
    "calorie", "kcal", "energy", "metabolism", "bmr", "bmi", "weight", "obesity",
    "digestion", "absorption", "intestine", "stomach", "enzyme",
    "water", "hydration", "deficiency", "supplement", "rda", "intake",
    "diabetes", "hypertension", "anemia", "osteoporosis",
    "pregnancy", "infant", "breastfeeding", "elderly", "athlete", "exercise",
    "vegetarian", "vegan", "guidelines", "serving",
]
