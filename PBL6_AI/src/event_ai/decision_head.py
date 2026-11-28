"""Linear logistic gate; labels must be reviewed before real training."""
from dataclasses import dataclass
import numpy as np


@dataclass
class LinearDecisionHead:
    weights: np.ndarray
    bias: float
    mean: np.ndarray
    scale: np.ndarray
    threshold: float = .5

    def __post_init__(self):
        self.weights=np.asarray(self.weights,dtype=np.float64)
        self.mean=np.asarray(self.mean,dtype=np.float64)
        self.scale=np.asarray(self.scale,dtype=np.float64)
        if (self.weights.ndim!=1 or not self.weights.size or self.mean.shape!=self.weights.shape
                or self.scale.shape!=self.weights.shape or np.any(self.scale<=0)
                or not all(np.isfinite(x).all() for x in (self.weights,self.mean,self.scale))
                or not np.isfinite(self.bias) or not 0<self.threshold<1):
            raise ValueError('Invalid decision head parameters')

    def probability(self,features):
        vector=np.asarray(features,dtype=np.float64)
        if vector.shape!=self.weights.shape or not np.isfinite(vector).all():
            raise ValueError('Invalid feature vector')
        score=((vector-self.mean)/self.scale)@self.weights+self.bias
        return float(1/(1+np.exp(-np.clip(score,-50,50))))

    def decide(self,features):
        return 'EMIT' if self.probability(features)>=self.threshold else 'WAIT'

    @classmethod
    def fit(cls,features,labels,epochs=200,learning_rate=.1,l2=.001):
        x=np.asarray(features,dtype=np.float64)
        if (x.ndim!=2 or not x.shape[1] or len(x)!=len(labels) or not np.isfinite(x).all()
                or set(labels)!={'WAIT','EMIT'}):
            raise ValueError('Finite features and both binary classes required')
        if type(epochs) is not int or epochs<=0 or not np.isfinite(learning_rate) or learning_rate<=0 or not np.isfinite(l2) or l2<0:
            raise ValueError('Invalid training configuration')
        mean=x.mean(axis=0)
        scale=x.std(axis=0)
        scale=np.where(scale>1e-8,scale,1.)
        x=(x-mean)/scale
        y=np.asarray([label=='EMIT' for label in labels],dtype=np.float64)
        # Balanced class weights prevent majority WAIT from dominating the fit.
        sample_weights=np.where(y==1,len(y)/(2*y.sum()),len(y)/(2*(1-y).sum()))
        weights=np.zeros(x.shape[1]); bias=0.
        for _ in range(epochs):
            predicted=1/(1+np.exp(-np.clip(x@weights+bias,-50,50)))
            error=(predicted-y)*sample_weights
            weights-=learning_rate*(x.T@error/len(y)+l2*weights)
            bias-=learning_rate*error.mean()
        return cls(weights,float(bias),mean,scale)

    def to_dict(self):
        return dict(schema_version=1,weights=self.weights.tolist(),bias=self.bias,
                    mean=self.mean.tolist(),scale=self.scale.tolist(),threshold=self.threshold)

    @classmethod
    def from_dict(cls,value):
        if set(value)!={'schema_version','weights','bias','mean','scale','threshold'} or value['schema_version']!=1:
            raise ValueError('Invalid decision head schema')
        return cls(**{k:v for k,v in value.items() if k!='schema_version'})
