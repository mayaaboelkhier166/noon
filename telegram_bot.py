import os
import aiohttp
import logging
from telegram import Update
from telegram.ext import (
    ApplicationBuilder,
    CommandHandler,
    MessageHandler,
    filters,
    ContextTypes,
)

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

# ── Configuration ─────────────────────────────────────────────────────────────
API_URL        = os.getenv("QA_API_URL", "http://localhost:8000/ask")
TELEGRAM_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")

# Supported Noon.com category slugs (mirrors TARGET_URLS in scraper.py)
VALID_CATEGORIES = {
    "electronics", "mobile-phones", "electronics-and-mobiles",
    "eg-fashion-women-cat", "eg-fashion-men-cat", "eg-kids-clothing",
    "beauty", "eg-health-nutrition", "home-kitchen",
    "baby", "toys", "grocery", "sports-eg", "eg-automotive", "stationery",
}


# ── /start ────────────────────────────────────────────────────────────────────
async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Send a welcome message when /start is issued."""
    context.user_data.pop("category", None)   # clear any previous filter
    welcome_message = (
        "🛍️ Welcome to the *Noon.com Shopping Assistant*! 🛍️\n\n"
        "I can help you find products, compare prices, and answer questions "
        "about items available on Noon.com Egypt — powered by live scraped data.\n\n"
        "Just type your question, for example:\n"
        '  • "What is the price of Samsung Galaxy S24?"\n'
        '  • "Show me laptops under 20000 EGP"\n'
        '  • "Best running shoes"\n\n'
        "Use /help to see all available commands."
    )
    await update.message.reply_text(welcome_message, parse_mode="Markdown")


# ── /help ─────────────────────────────────────────────────────────────────────
async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """List all available bot commands."""
    help_text = (
        "*Available commands:*\n\n"
        "/start — Show the welcome message and reset settings\n"
        "/help — Show this help message\n"
        "/category <slug> — Restrict search to a specific Noon.com category\n"
        "                    e.g. `/category electronics`\n"
        "/clearcategory — Remove the active category filter\n\n"
        "*Supported category slugs:*\n"
        "`electronics`, `mobile-phones`, `beauty`, `home-kitchen`,\n"
        "`grocery`, `sports-eg`, `toys`, `baby`, `stationery`,\n"
        "`eg-fashion-women-cat`, `eg-fashion-men-cat`, `eg-kids-clothing`,\n"
        "`eg-health-nutrition`, `eg-automotive`, `electronics-and-mobiles`\n\n"
        "Simply type any shopping question to get started!"
    )
    await update.message.reply_text(help_text, parse_mode="Markdown")


# ── /category ────────────────────────────────────────────────────────────────
async def set_category(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """
    Set a category filter for all subsequent questions in this session.
    Usage: /category <slug>
    """
    if not context.args:
        await update.message.reply_text(
            "Please provide a category slug, e.g. `/category electronics`\n"
            "Use /help to see the full list of valid categories.",
            parse_mode="Markdown",
        )
        return

    slug = context.args[0].lower().strip()
    if slug not in VALID_CATEGORIES:
        await update.message.reply_text(
            f"❌ Unknown category: `{slug}`\n"
            "Use /help to see the full list of valid category slugs.",
            parse_mode="Markdown",
        )
        return

    context.user_data["category"] = slug
    await update.message.reply_text(
        f"✅ Category filter set to *{slug}*.\n"
        "All your questions will now be scoped to this category.\n"
        "Use /clearcategory to remove the filter.",
        parse_mode="Markdown",
    )


# ── /clearcategory ────────────────────────────────────────────────────────────
async def clear_category(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Remove the active category filter."""
    removed = context.user_data.pop("category", None)
    if removed:
        await update.message.reply_text(
            f"✅ Category filter *{removed}* has been cleared. "
            "Searching across all Noon.com categories now.",
            parse_mode="Markdown",
        )
    else:
        await update.message.reply_text("No category filter was active.")


# ── message handler ───────────────────────────────────────────────────────────
async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Forward the user's question to the FastAPI backend and return the answer."""
    user_question = update.message.text
    category      = context.user_data.get("category")   # may be None

    await context.bot.send_chat_action(
        chat_id=update.effective_chat.id, action="typing"
    )

    try:
        async with aiohttp.ClientSession() as session:
            payload: dict = {"question": user_question, "top_k": 5}
            if category:
                payload["domain"] = category

            async with session.post(API_URL, json=payload, timeout=aiohttp.ClientTimeout(total=30)) as response:
                if response.status == 200:
                    data       = await response.json()
                    answer     = data.get("answer", "Sorry, I couldn't find an answer.")
                    confidence = data.get("confidence", 0.0)

                    # ── Format reply ─────────────────────────────────────────
                    reply_text = answer

                    # Category reminder if active
                    if category:
                        reply_text = f"_(Filtered to: {category})_\n\n" + reply_text

                    # Low-confidence notice — updated to mention Noon.com
                    if confidence < 0.2:
                        reply_text += (
                            "\n\n⚠️ _(Low confidence — the scraped data may not cover "
                            "this product. Browse [Noon.com](https://www.noon.com/egypt-en/) "
                            "directly for the latest listings.)_"
                        )

                    await update.message.reply_text(reply_text, parse_mode="Markdown")

                else:
                    error_text = await response.text()
                    logger.error(f"API Error {response.status}: {error_text}")
                    await update.message.reply_text(
                        "Sorry, there was an error communicating with the Noon.com knowledge base."
                    )

    except aiohttp.ClientConnectorError:
        logger.error("Could not connect to QA API at %s", API_URL)
        await update.message.reply_text(
            "⚠️ Cannot reach the QA server. Please try again in a moment."
        )
    except Exception as exc:
        logger.error(f"Failed to process message: {exc}")
        await update.message.reply_text(
            "Sorry, I am currently unable to process your request."
        )


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    if not TELEGRAM_TOKEN:
        print("Error: TELEGRAM_BOT_TOKEN environment variable not set.")
        print("Set it with:  export TELEGRAM_BOT_TOKEN='your:token'")
        exit(1)

    app = ApplicationBuilder().token(TELEGRAM_TOKEN).build()

    app.add_handler(CommandHandler("start",         start))
    app.add_handler(CommandHandler("help",          help_command))
    app.add_handler(CommandHandler("category",      set_category))
    app.add_handler(CommandHandler("clearcategory", clear_category))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))

    print("🛍️ Noon.com Shopping Assistant Bot is running …")
    app.run_polling()

