from ibm_watsonx_ai import Credentials
from ibm_watsonx_ai.foundation_models import ModelInference
from pydantic import BaseModel, Field, ValidationError
from typing import List, Optional
import json
import os
import shutil
import io
import unittest
from unittest.mock import patch

# Paths are resolved from the project root, so the script works from any folder
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FILEPATH = os.path.join(BASE_DIR, 'data', 'processed', 'structured_restaurant_data.json')
BACKUP_PATH = FILEPATH + '.bak'
EXAMPLE_RESTAURANT_PARAGRAPH = 'Down in **Santa Monica**, **Mar de Cortez** serves as a **sun-drenched**, **casual taqueria** specializing in **Baja-style seafood**. With a **4.2/5** rating, it captures the salt-air energy of the coast through its signature beer-battered snapper tacos and zesty octopus ceviche, making it a premier spot for open-air dining near the pier. Price range: $'

# The correct structured output for the example paragraph (used for one-shot prompting)
EXAMPLE_OUTPUT = """
{
    "name": "Mar de Cortez",
    "location": "Santa Monica",
    "type": "casual taqueria",
    "food_style": "Baja-style seafood",
    "rating": 4.2,
    "price_range": 1,
    "signatures": ["beer-battered snapper tacos", "zesty octopus ceviche"],
    "vibe": "salt-air energy",
    "environment": "a premier sun-drenched spot for open-air dining near the pier.",
    "shortcomings": []
}
"""


# ---------------- Helper functions ----------------

class Restaurant(BaseModel):
    """Schema every restaurant record must follow (same as Lesson 1)."""
    name: str
    location: str
    type: str
    food_style: str
    rating: Optional[float] = None
    price_range: Optional[int] = None
    signatures: List[str] = Field(default_factory=list)
    vibe: Optional[str] = None
    environment: str
    shortcomings: List[str] = Field(default_factory=list)


def load_data(file_path):
    """Load the restaurant list from the JSON file (empty list if the file is missing)."""
    if not os.path.exists(file_path):
        return []
    with open(file_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def save_data(data, file_path, backup_path):
    """Back up the current file first, then write the new data."""
    if os.path.exists(file_path):
        shutil.copy(file_path, backup_path)
    with open(file_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=4, ensure_ascii=False)


def show_restaurant_card(res, index):
    """Print one restaurant record in a readable card format."""
    print(f"\n----- Record #{index} -----")
    for key, value in res.items():
        if isinstance(value, list):
            value = ", ".join(str(v) for v in value) if value else "None"
        print(f"{key:>13}: {value}")
    print("-" * 26)


def ask_index(data, prompt="Enter record index: "):
    """Ask for a record index and return it if valid, otherwise None."""
    try:
        idx = int(input(prompt))
    except (ValueError, TypeError):
        return None
    if 0 <= idx < len(data):
        return idx
    return None


# ---------------- Exercise 1: LLM functions ----------------

#Update your restaurant_data_structure_prompt_generation
def restaurant_data_structure_prompt_generation(restaurant_paragraph):
    base_system_msg = """
You are a precise data extraction assistant.
You read one restaurant description and convert it into a single JSON object that follows the required schema exactly.
You only use facts stated in the description and never invent details.
You output raw JSON only: no markdown, no code fences, no comments and no explanations.
"""
    base_user_prompt = f"""
Task:
Extract the following fields from the restaurant description and return them as ONE JSON object with exactly these keys:
- "name" (string): the restaurant name
- "location" (string): the city or neighborhood
- "type" (string): the kind of restaurant, for example "casual taqueria"
- "food_style" (string): the cuisine or food style
- "rating" (number): the numeric rating, for example 4.2. Use null if not given
- "price_range" (integer): count the dollar signs. $ = 1, $$ = 2, $$$ = 3, $$$$ = 4. Use null if not given
- "signatures" (list of strings): signature or standout dishes. Use [] if none
- "vibe" (string): the mood or energy of the place in a few words. Use null only if not described
- "environment" (string): a short description of the setting
- "shortcomings" (list of strings): any drawbacks mentioned. Use [] if none

Rules: use double quotes, valid JSON, numbers not strings for rating and price_range, and return only the JSON object.

Restaurant description:
{restaurant_paragraph}

Example:
Input Restaurant Description: {EXAMPLE_RESTAURANT_PARAGRAPH}
Output:
{EXAMPLE_OUTPUT}
"""
    return base_system_msg, base_user_prompt


# Granite is used here because it is cheap and strong enough for structured extraction
def llm_model(system_msg, prompt_txt, params=None):
    model_id = "ibm/granite-4-h-small"
    project_id = "skills-network"
    credentials = Credentials(
        url="https://us-south.ml.cloud.ibm.com",
    )
    model = ModelInference(
        model_id=model_id,
        credentials=credentials,
        project_id=project_id
    )
    messages = [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": prompt_txt}
    ]
    response = model.chat(messages=messages, params=params)
    return response["choices"][0]["message"]["content"]


def JSON_auto_repair_prompts(response, error_message):
    auto_repair_system_msg = """
You are a JSON repair expert.
Your only job is to fix a malformed or schema-invalid JSON object so that it passes validation.
Keep the original values whenever possible and do not invent new information.
Return only the corrected raw JSON object: no markdown, no code fences and no explanations.
"""
    auto_repair_prompt = f"""
The following output was supposed to be a single JSON object describing a restaurant, but it failed schema validation.

Required schema (key: type):
name: string, location: string, type: string, food_style: string,
rating: number or null, price_range: integer or null, signatures: list of strings,
vibe: string or null, environment: string, shortcomings: list of strings

Invalid output:
{response}

Validation error message:
{error_message}

Fix every problem in the error message and any JSON syntax problems (missing commas, quotes, brackets, code fences or extra text).
Keep exactly the keys in the schema. Return only the corrected JSON object.
"""
    return auto_repair_system_msg, auto_repair_prompt


def new_data_entry_process(paragraph, itemId):
    """Turn one raw restaurant paragraph into a validated record with an itemId."""
    MAX_REPAIR_ATTEMPTS = 5

    # Step 1: generate the first structured answer with the one-shot prompt
    system_msg, user_prompt = restaurant_data_structure_prompt_generation(paragraph)
    candidate_json_output = llm_model(system_msg, user_prompt)

    # Step 2: validate against the schema, and auto-repair with the LLM if it fails
    attempts = 0
    while True:
        try:
            restaurant = Restaurant.model_validate_json(candidate_json_output)
            break
        except ValidationError as e:
            attempts += 1
            if attempts > MAX_REPAIR_ATTEMPTS:
                raise RuntimeError(f"Could not structure the restaurant after {MAX_REPAIR_ATTEMPTS} repair attempts")
            repair_system_msg, repair_prompt = JSON_auto_repair_prompts(candidate_json_output, e.json())
            candidate_json_output = llm_model(repair_system_msg, repair_prompt)

    # Step 3: convert to a dict and attach the itemId so it matches the rest of the database
    new_record = restaurant.model_dump()
    new_record['itemId'] = itemId
    return new_record


# ---------------- Exercise 2: the main UI ----------------

def manage_restaurants(file_path, backup_path):
    while True:
        data = load_data(file_path)
        print(f"\n🏨 RESTAURANT DATABASE | Records: {len(data)}")
        print("1. Browse All (Names)")
        print("2. View Detailed Record")
        print("3. Add New Restaurant")
        print("4. Edit Restaurant Info")
        print("5. Delete Restaurant")
        print("6. Exit")

        choice = input("\nAction: ")

        if choice == '1':
            print("\n--- Current Listings ---")
            for i, res in enumerate(data):
                print(f"{i}. {res.get('name', 'N/A')}")

        elif choice == '2':
            idx = ask_index(data)
            if idx is not None:
                show_restaurant_card(data[idx], idx)
            else:
                print("invalid index.")

        elif choice in ['3', '4', '5']:
            # Strict Security Warning
            print("\n⚠️ SECURITY WARNING: You are entering write-mode.")
            print("Changes will be saved to the database immediately.")
            confirm = str(input("Are you sure? (type 'yes' to proceed): ")).lower()
            if confirm != 'yes':
                print("Operation cancelled.")
                continue

            if choice == '3': # ADD NEW DATA
                itemId = 1000000 + len(data) + 1 #the item id for the new restaurant
                paragraph = input("Paste the new restaurant description: ")
                new_record = new_data_entry_process(paragraph, itemId)
                data.append(new_record)
                save_data(data, file_path, backup_path)
                print("✅ Restaurant added.")

            elif choice == '4': # EDIT DATA
                idx = ask_index(data)
                if idx is None:
                    print("invalid index.")
                    continue
                record = data[idx]
                print("Press Enter to keep the current value.")
                for key in list(record.keys()):
                    if key == 'itemId':
                        continue  # the id should never change
                    current = record[key]
                    new_value = input(f"{key} [{current}]: ").strip()
                    if not new_value:
                        continue
                    if isinstance(current, list):
                        record[key] = [v.strip() for v in new_value.split(',') if v.strip()]
                    elif key == 'rating':
                        record[key] = float(new_value)
                    elif key == 'price_range':
                        record[key] = int(new_value)
                    else:
                        record[key] = new_value
                save_data(data, file_path, backup_path)
                print("✅ Record updated.")

            elif choice == '5': # DELETE DATA
                idx = ask_index(data)
                if idx is None:
                    print("invalid index.")
                    continue
                removed = data.pop(idx)
                save_data(data, file_path, backup_path)
                print(f"✅ Restaurant deleted: {removed.get('name', 'N/A')}")

        elif choice == '6': # EXIT
            break
        else:
            print("Invalid input.")


# ---------------- Exercise 3: Unit tests ----------------

class TestRestaurantDatabase(unittest.TestCase):
    
    def setUp(self):
        """Create a temporary clean database for testing."""
        self.test_file = 'structured_restaurant_data_unit_test.json'
        self.test_file_backup = 'structured_restaurant_data_unit_test.json.bak'
        self.initial_data = [{"name": "Test Cafe", "location": "Test City"}]
        with open(self.test_file, 'w') as f:
            json.dump(self.initial_data, f)

    def tearDown(self):
        """Clean up the test file after tests."""
        if os.path.exists(self.test_file):
            os.remove(self.test_file)
        if os.path.exists(self.test_file_backup):
            os.remove(self.test_file_backup)

    @patch('builtins.input')
    @patch('sys.stdout', new_callable=io.StringIO)
    def test_add_and_delete_restaurant_success(self, mock_stdout, mock_input):
        """
        Test Scenario: Add a new restaurant.
        Inputs: '3' (Add), 'yes' (Confirm), 'New Burger Joint', '6' (Exit)
        """
        # We mock the sequence of user inputs
        mock_restaurant = 'The Copper Sprout is a high-concept, Modern Appalachian farm-to-table destination that blends an industrial-chic aesthetic with rustic forest charm, featuring reclaimed wood and amber lighting to create a sophisticated yet cozy vibe. Priced in the $$ category, the menu celebrates seasonal foraging and local heritage, headlined by signature dishes like Cast-Iron Smoked Trout with pickled fiddlehead ferns and hand-foraged Wild Mushroom Risotto with aged goat cheese. The experience is designed to be intimate and earthy, making it a premier spot for those seeking high-quality, smokehouse-influenced cuisine in a refined, atmospheric setting.'
        mock_input.side_effect = ['3', 'yes', mock_restaurant, '6']
        
        # Run the app
        try:
            manage_restaurants(self.test_file, self.test_file_backup)
        except SystemExit:
            pass # Handle exit if your script uses sys.exit()

        # Check if the data was actually saved
        with open(self.test_file, 'r') as f:
            data = json.load(f)
        
        print(data)
        self.assertEqual(len(data), 2)
        self.assertIn("✅ Restaurant added.", mock_stdout.getvalue())

        mock_input.side_effect = ['5', 'yes', 1, '6']
        
        # Run the app
        try:
            manage_restaurants(self.test_file, self.test_file_backup)
        except SystemExit:
            pass # Handle exit if your script uses sys.exit()

        # Check if the data was actually saved
        with open(self.test_file, 'r') as f:
            data = json.load(f)
        
        print(data)
        self.assertEqual(len(data), 1)

    @patch('builtins.input')
    @patch('sys.stdout', new_callable=io.StringIO)
    def test_delete_security_cancel(self, mock_stdout, mock_input):
        """
        Test Scenario: Try to delete but say 'no' to security warning.
        Inputs: '5' (Delete), 'no' (Cancel), '6' (Exit)
        """
        mock_input.side_effect = ['5', 'no', '6']
        
        manage_restaurants(self.test_file, self.test_file_backup)
        
        with open(self.test_file, 'r') as f:
            data = json.load(f)
        
        self.assertEqual(len(data), 1) # Data should remain unchanged
        self.assertIn("Operation cancelled.", mock_stdout.getvalue())
        
if __name__ == "__main__":
    unittest.main() # Unit Test
    # manage_restaurants(FILEPATH, BACKUP_PATH) # Actual UI Call
