"""Generates a realistic nutrition textbook dataset to properly test the RAG system."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SAMPLE_DIR = ROOT / "sample_docs" / "nutrition"

def generate_book():
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    
    chapters = {
        "ch01_macronutrients.md": """# Chapter 1: The Macronutrients
## 1.1 Introduction
The human body requires energy to function. This energy is derived from macronutrients: carbohydrates, proteins, and fats. While vitamins and minerals are essential, they do not provide energy (calories).
## 1.2 Carbohydrates
Carbohydrates are the body's preferred energy source. They are classified as simple (sugars) or complex (starches and fibers). 
* **Monosaccharides:** Glucose, fructose, galactose.
* **Disaccharides:** Sucrose (table sugar), lactose (milk sugar), maltose.
* **Polysaccharides:** Starch (storage form in plants), Glycogen (storage form in animals), Fiber.
## 1.3 Lipids (Fats)
Lipids are essential for hormone production, cell membrane structure, and the absorption of fat-soluble vitamins (A, D, E, K). 
* **Saturated fats:** Found in animal products (butter, lard) and some plant oils (coconut). High intake is linked to cardiovascular disease.
* **Unsaturated fats:** Monounsaturated (olive oil, avocados) and Polyunsaturated (Omega-3 and Omega-6 fatty acids).
* **Trans fats:** Artificially hydrogenated oils. Should be avoided entirely.
""",
        "ch02_micronutrients.md": """# Chapter 2: Vitamins and Minerals
## 2.1 Water-Soluble Vitamins
These vitamins dissolve in water and are not stored in the body; excess amounts are excreted in urine. They must be consumed daily.
* **Vitamin C (Ascorbic Acid):** Vital for collagen synthesis, antioxidant defense, and iron absorption. Deficiency leads to scurvy.
* **B-Complex Vitamins:** Include Thiamin (B1), Riboflavin (B2), Niacin (B3), B6, B12, Folate, Biotin, and Pantothenic Acid. They act as coenzymes in energy metabolism.
## 2.2 Fat-Soluble Vitamins
These vitamins are absorbed with dietary fats and stored in the liver and adipose tissue. Toxicity is possible with high supplementation.
* **Vitamin A:** Essential for vision, immune function, and skin health. Found in liver, dairy, and beta-carotene rich foods (carrots, sweet potatoes).
* **Vitamin D:** Regulates calcium absorption and bone health. Synthesized via sunlight exposure.
* **Vitamin E:** A potent antioxidant.
* **Vitamin K:** Essential for blood clotting.
## 2.3 Major Minerals
* **Calcium:** 99% is stored in bones and teeth. Regulated by Vitamin D and parathyroid hormone.
* **Sodium:** Maintains fluid balance and nerve function. High intake is linked to hypertension.
* **Potassium:** Regulates blood pressure and muscle contractions. Found abundantly in bananas and potatoes.
""",
        "ch03_proteins.md": """# Chapter 3: Proteins
## 3.1 Structure and Function
Proteins are polymers of amino acids linked by peptide bonds. Twenty standard amino acids exist; 9 are essential (must be obtained from diet): Histidine, Isoleucine, Leucine, Lysine, Methionine, Phenylalanine, Threonine, Tryptophan, Valine.
Proteins have four levels of structure:
1. Primary: Amino acid sequence.
2. Secondary: Alpha-helices and beta-sheets.
3. Tertiary: 3D folded shape.
4. Quaternary: Multi-subunit complexes (e.g., hemoglobin).
## 3.2 Protein Digestion
Begins in the stomach. Hydrochloric acid denatures proteins, and the enzyme **pepsin** cleaves peptide bonds. Digestion continues in the small intestine via pancreatic proteases (trypsin, chymotrypsin).
## 3.3 Sources and Requirements
Animal sources (meat, eggs, dairy) are "complete" proteins, providing all essential amino acids. Plant sources (legumes, grains) are generally "incomplete" but complementary (e.g., rice and beans).
The RDA for healthy adults is **0.8 g/kg of body weight per day**. Athletes may require 1.2–2.0 g/kg/day.
""",
        "ch04_energy_balance.md": """# Chapter 4: Energy Balance and Weight Management
## 4.1 Energy In vs. Energy Out
Weight is determined by the balance between caloric intake and energy expenditure. 
* **Basal Metabolic Rate (BMR):** The energy required for basic physiological functions at rest. Accounts for 60-70% of total daily energy expenditure (TDEE).
* **Thermic Effect of Food (TEF):** Energy used to digest, absorb, and metabolize nutrients. Accounts for ~10% of TDEE.
* **Physical Activity:** The most variable component.
## 4.2 Obesity and Health Risks
Excess adipose tissue (body fat) increases the risk of Type 2 Diabetes, Cardiovascular Disease, Hypertension, and certain cancers. Body Mass Index (BMI) is a common screening tool, calculated as weight (kg) / height (m)^2.
A BMI of 18.5–24.9 is considered normal, 25–29.9 is overweight, and 30+ is obese.
"""
    }

    for filename, content in chapters.items():
        path = SAMPLE_DIR / filename
        path.write_text(content, encoding="utf-8")
        print(f"✅ Created textbook chapter: {path.name}")

if __name__ == "__main__":
    generate_book()