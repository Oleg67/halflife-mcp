"""Entry point for the Claude Desktop bundle: serve halflife-mcp over stdio."""

import sys

from halflife_mcp.server import main

sys.exit(main())
