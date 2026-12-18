"""Project page claims and local assets must agree with the manuscript data file."""
import json
import unittest
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlsplit, unquote

ROOT = Path(__file__).resolve().parents[1] / 'page'


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids, self.links = set(), []

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if 'id' in a:
            self.ids.add(a['id'])
        for key in ('href', 'src'):
            if key in a:
                self.links.append(a[key])


class TestPage(unittest.TestCase):
    def test_local_links_and_fragments(self):
        parser = Links()
        parser.feed((ROOT / 'index.html').read_text(encoding='utf-8'))
        for link in parser.links:
            parsed = urlsplit(link)
            if parsed.scheme or parsed.netloc:
                continue
            if parsed.path:
                path = (ROOT / unquote(parsed.path)).resolve()
                self.assertTrue(path.is_relative_to(ROOT) and path.is_file(), link)
            if parsed.fragment:
                self.assertIn(parsed.fragment, parser.ids, link)

    def test_result_means_and_gain(self):
        result = json.loads((ROOT / 'results.json').read_text(encoding='utf-8'))
        self.assertEqual(result['targets'], ['XrayPI', 'HiXray', 'DVXray', 'SIXray'])
        craft, dino = result['methods'][:2]
        avg = lambda xs: sum(xs) / len(xs)
        self.assertAlmostEqual(avg(craft['accuracy']), 34.9025)
        self.assertAlmostEqual(avg(craft['macro_f1']), 28.2875)
        self.assertAlmostEqual(avg(craft['macro_f1']) - avg(dino['macro_f1']), 3.8525)
        html = (ROOT / 'index.html').read_text(encoding='utf-8')
        for value in ('34.90', '28.29', '+3.85'):
            self.assertIn(value, html)
        self.assertNotIn('arxiv.org/abs/', html)
        self.assertNotIn('template DOI', html)


if __name__ == '__main__':
    unittest.main()
