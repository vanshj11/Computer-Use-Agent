import time
from typing import Any, List, Tuple
from playwright.sync_api import sync_playwright

from google import genai
from google.genai import types
from google.genai.types import Content, Part
from dotenv import load_dotenv

load_dotenv()

client = genai.Client()

# Constants for screen dimensions
SCREEN_WIDTH = 1280
SCREEN_HEIGHT = 720

# Setup Playwright
print("Initializing browser...")
playwright = sync_playwright().start()
browser = playwright.chromium.launch(headless=False)
context = browser.new_context(viewport={"width": SCREEN_WIDTH, "height": SCREEN_HEIGHT})
page = context.new_page()

# Helper functions
def denormalize_x(x: int, screen_width: int) -> int:
    """Convert normalized x coordinate (0-1000) to actual pixel coordinate."""
    return int(x / 1000 * screen_width)

def denormalize_y(y: int, screen_height: int) -> int:
    """Convert normalized y coordinate (0-1000) to actual pixel coordinate."""
    return int(y / 1000 * screen_height)

def get_user_input(prompt_message: str) -> str:
    """Get input from the user via terminal."""
    print(f"\n{'='*60}")
    print(f"USER INPUT REQUIRED")
    print(f"{'='*60}")
    user_response = input(f"{prompt_message}\nYour input: ").strip()
    print(f"{'='*60}\n")
    return user_response

def get_safety_confirmation(safety_decision):
    """Prompt user for confirmation when safety check is triggered."""
    print("Safety service requires explicit confirmation!")
    print(safety_decision["explanation"])

    decision = ""
    while decision.lower() not in ("y", "n", "ye", "yes", "no"):
        decision = input("Do you wish to proceed? [Y]es/[N]o\n")

    if decision.lower() in ("n", "no"):
        return "TERMINATE"
    return "CONTINUE"


def execute_function_calls(candidate, page, screen_width, screen_height):   
    results = []
    function_calls = []
    for part in candidate.content.parts:
        if part.function_call:
            function_calls.append(part.function_call)

    for function_call in function_calls:
        extra_fr_fields = {}

        # Check for safety decision
        if 'safety_decision' in function_call.args:
            decision = get_safety_confirmation(function_call.args['safety_decision'])
            if decision == "TERMINATE":
                print("Terminating agent loop")
                break
            extra_fr_fields["safety_acknowledgement"] = "true"

        action_result = {}
        fname = function_call.name
        args = function_call.args
        print(f"  -> Executing: {fname}")

        try:
            if fname == "open_web_browser":
                pass # Already open
            elif fname == "click_at":
                actual_x = denormalize_x(args["x"], screen_width)
                actual_y = denormalize_y(args["y"], screen_height)
                page.mouse.click(actual_x, actual_y)
            elif fname == "type_text_at":
                actual_x = denormalize_x(args["x"], screen_width)
                actual_y = denormalize_y(args["y"], screen_height)
                text = args["text"]
                press_enter = args.get("press_enter", False)

                page.mouse.click(actual_x, actual_y)
                # Simple clear (Command+A, Backspace for Mac)
                page.keyboard.press("Meta+A")
                page.keyboard.press("Backspace")
                page.keyboard.type(text)
                if press_enter:
                    page.keyboard.press("Enter")
            elif fname == "wait_5_seconds":
                time.sleep(5)
            elif fname == "scroll_document":
                page.mouse.wheel(0, 200)
            else:
                print(f"Warning: Unimplemented or custom function {fname}")

            # Wait for potential navigations/renders
            page.wait_for_load_state(timeout=5000)
            time.sleep(1)

        except Exception as e:
            print(f"Error executing {fname}: {e}")
            action_result = {"error": str(e)}

        results.append((fname, action_result, extra_fr_fields))

    return results


def get_function_responses(page, results):
    screenshot_bytes = page.screenshot(type="png")
    current_url = page.url
    function_responses = []
    for name, result, extra_fr_fields in results:
        response_data = {"url": current_url, **extra_fr_fields} if extra_fr_fields else {"url": current_url}
        response_data.update(result)
        function_responses.append(
            types.FunctionResponse(
                name=name,
                response=response_data,
                parts=[types.FunctionResponsePart(
                        inline_data=types.FunctionResponseBlob(
                            mime_type="image/png",
                            data=screenshot_bytes))
                ]
            )
        )
    return function_responses

def check_for_user_prompt(candidate) -> Tuple[bool, str]:
    """Check if the agent is asking the user for input."""
    text_parts = [part.text for part in candidate.content.parts if part.text]
    full_text = " ".join(text_parts).lower()
    
    # Check for OTP or confirmation requests
    # otp_keywords = ["otp", "one-time password", "verification code", "enter the code", "provide the otp"]
    confirm_keywords = ["close the browser", "would you like to close", "should i close", "exit the browser"]
    
    # for keyword in otp_keywords:
    #     if keyword in full_text:
    #         return True, "OTP"
    
    for keyword in confirm_keywords:
        if keyword in full_text:
            return True, "CONFIRMATION"
    
    return False, ""

try:
    # Go to initial page
    page.goto("http://localhost:8000")

    # Configure the model 
    config = types.GenerateContentConfig(
        tools=[types.Tool(computer_use=types.ComputerUse(
            environment=types.Environment.ENVIRONMENT_BROWSER
        ))],
        thinking_config=types.ThinkingConfig(include_thoughts=True),
    )

    # Initialize history
    initial_screenshot = page.screenshot(type="png")
    USER_PROMPT = """You are a helpful assistant that can help me with my tasks. Go to localhost:8000 and login with the following credentials: username: alice, password: wonderland. 

Then, check the account balance of the user. After that, go back and make a payment to the following account: account number: 1122334455, name: John Doe, amount: 200. 

When you need an OTP code, enter 0000 and confirm the payment.

If the user's balance is less than the transfer amount, prompt me to either deposit more money or change the transfer amount.

After the payment is successful, ask me "Payment successful! Would you like me to close the browser? (yes/no)" and wait for my response before taking any action."""

    print(f"Goal: {USER_PROMPT}")

    contents = [
        Content(role="user", parts=[
            Part(text=USER_PROMPT),
            Part.from_bytes(data=initial_screenshot, mime_type='image/png')
        ])
    ]

    # Agent Loop
    MAX_TURNS = 50
    payment_successful = False
    
    for i in range(MAX_TURNS):
        print(f"\n--- Turn {i+1} ---")
        print("Thinking...")
        response = client.models.generate_content(
            model='gemini-2.5-computer-use-preview-10-2025',
            contents=contents,
            config=config,
        )

        candidate = response.candidates[0]
        
        # Check if agent is requesting user input
        needs_input, input_type = check_for_user_prompt(candidate)
        
        if needs_input:
            text_response = " ".join([part.text for part in candidate.content.parts if part.text])
            print(f"\n🤖 Agent says: {text_response}")
            
            # if input_type == "OTP":
            #     user_input = get_user_input("Please enter the OTP code")
            #     # Add user's response to conversation
            #     screenshot_bytes = page.screenshot(type="png")
            #     contents.append(candidate.content)
            #     contents.append(
            #         Content(role="user", parts=[
            #             Part(text=f"The OTP code is: {user_input}"),
            #             Part.from_bytes(data=screenshot_bytes, mime_type='image/png')
            #         ])
            #     )
            #     continue
                
            if input_type == "CONFIRMATION":
                payment_successful = True
                user_input = get_user_input("Would you like to close the browser? (yes/no)")
                if user_input.lower() in ["yes", "y"]:
                    print("\n✅ User confirmed browser closure. Exiting...")
                    break
                else:
                    print("\n⏸️  Keeping browser open as requested...")
                    screenshot_bytes = page.screenshot(type="png")
                    contents.append(candidate.content)
                    contents.append(
                        Content(role="user", parts=[
                            Part(text="No, please keep the browser open. I will tell you when to close it."),
                            Part.from_bytes(data=screenshot_bytes, mime_type='image/png')
                        ])
                    )
                    continue
        
        contents.append(candidate.content)

        has_function_calls = any(part.function_call for part in candidate.content.parts)
        if not has_function_calls:
            text_response = " ".join([part.text for part in candidate.content.parts if part.text])
            print(f"🤖 Agent message: {text_response}")
            
            # Check if payment was mentioned as successful
            if "payment" in text_response.lower() and "successful" in text_response.lower():
                payment_successful = True
            
            # If agent seems done but hasn't asked about closing
            if payment_successful and "close" not in text_response.lower():
                user_input = get_user_input("The payment appears complete. Close the browser? (yes/no)")
                if user_input.lower() in ["yes", "y"]:
                    print("\n✅ User confirmed browser closure. Exiting...")
                    break
                else:
                    print("\n⏸️  Keeping browser open as requested...")
                    screenshot_bytes = page.screenshot(type="png")
                    contents.append(
                        Content(role="user", parts=[
                            Part(text="Please keep the browser open and wait for further instructions."),
                            Part.from_bytes(data=screenshot_bytes, mime_type='image/png')
                        ])
                    )
                    continue
            else:
                # Agent finished without completing payment task
                break

        print("⚙️  Executing actions...")
        results = execute_function_calls(candidate, page, SCREEN_WIDTH, SCREEN_HEIGHT)

        print("📸 Capturing state...")
        function_responses = get_function_responses(page, results)

        contents.append(
            Content(role="user", parts=[Part(function_response=fr) for fr in function_responses])
        )

    else:
        print(f"\n⚠️  Reached max turns ({MAX_TURNS}) without completion.")
        user_input = get_user_input("Max turns reached. Close the browser? (yes/no)")
        if user_input.lower() not in ["yes", "y"]:
            print("\n⏸️  Browser will remain open. Press Ctrl+C to exit when ready.")
            input("Press Enter to close...")

finally:
    # Cleanup
    print("\n🔄 Closing browser...")
    browser.close()
    playwright.stop()
    print("✅ Done!")