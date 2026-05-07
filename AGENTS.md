# AGENTS.md for Spiderer

## Quick Start

### Setup
No special setup required beyond Python dependencies.

### Key Commands

#### Run the Spiderer
```bash
python3 spiderer.py <url> [options]
```

#### Run with JSON Output
```bash
python3 spiderer.py <url> -j output.json
```

#### Run with Verbose Logging
```bash
python3 spiderer.py <url> -v
```

#### Run with Filters
```bash
python3 spiderer.py <url> -ae html -as 200 -re
```

## Architecture

### Modules
- **specialized/**: Domain-specific modules for URL management, HTML parsing, filtering, and HTTP sessions.
- **generic/**: Utility modules for configuration and general-purpose functions.
- **spiderer.py**: Main entry point that orchestrates the modules.

### Key Components
- **Url**: Represents and validates URLs.
- **Finding**: Represents discovered URLs and their metadata.
- **FindingsManager**: Manages the collection of discovered URLs.
- **HTMLParser**: Extracts URLs from HTML content.
- **FilterManager**: Applies filters to discovered URLs.
- **HTTPSession**: Handles HTTP requests and sessions.
- **Spiderer**: Orchestrates the scraping process.

## Testing
No formal test suite is provided. Verify functionality by running the Spiderer against known URLs and checking the output.

## Conventions
- Use `logger.py` for all logging.
- Follow the existing code style and structure.
- Keep modules focused on a single responsibility.

## Gotchas
- Ensure all modules are importable from the `modules/` directory.
- Handle edge cases in URL parsing and validation carefully.
- Respect the `robots.txt` and rate limits when scraping.

## References
- `logger.py`: Custom logging setup.
- `modules/`: Contains all specialized and generic modules.
- `spiderer.py`: Main entry point and CLI interface.