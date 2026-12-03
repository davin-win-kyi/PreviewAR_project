# webscrape_run3

Listing photos for run 3's products, re-downloaded on November 28, 2026 for run 7's photo choice. Run 3's own scraper output isn't on this machine, so the photos come from the scraper in `~/PreviewAR-Scraping` (its page loading and image collection only: the dimension step, which calls Gemini, wasn't run, and no API key was used). The script is `run7_tests/scripts/scrape_photos.py`.

Each `<name>/` holds `images/image_NN.jpg` (up to 10 photos, in the listing's order) and `product.json` (the listing URL, page title, and each photo's URL).

- 23 products are here: the 31 products without photos from the scraper's April run, minus the 8 eBay listings. eBay served the scraper an error page for every listing (its block page for automated browsers), so `bed#2`, `cabinet#4`, `desk#4`, `lamp#4`, `shelf#4`, `table#4`, `table#5` and `wardrobe#5` have empty folders.
- The other 19 products' photos are in `run5_tests/listing_photos/`, from the April run (`~/PreviewAR-Scraping/urls_out.json`). `bed#5`'s IKEA page now shows other products, so run 7 used both its new photos and the April set.
- Listings may have changed since run 3 scraped them. Amazon serves the alternate photos at 500 px.
