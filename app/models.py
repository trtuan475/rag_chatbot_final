from pydantic import BaseModel
from typing import Optional, List

class ProductBase(BaseModel):
    name: str
    content: Optional[str] = ""
    gender: Optional[str] = ""
    color: Optional[str] = ""
    season: Optional[str] = ""
    year: Optional[int] = None
    article_type: Optional[str] = ""
    image_url: Optional[str] = ""
    price: Optional[float] = 0.0

class ProductCreate(ProductBase):
    pass

class ProductUpdate(ProductBase):
    pass

class Product(ProductBase):
    id: str
    shop_id: str

class ShopBase(BaseModel):
    name: str

class ShopCreate(ShopBase):
    pass

class Shop(ShopBase):
    id: str
    products: List[Product] = []